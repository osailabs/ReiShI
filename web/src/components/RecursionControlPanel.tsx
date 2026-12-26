import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Brain,
  CheckCircle2,
  Fingerprint,
  GitBranch,
  Lock,
  Pause,
  Play,
  RefreshCw,
  Repeat,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Zap,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  DeterminismAuditReportItem,
  RecursionCycleItem,
  RecursionCycleRequest,
  RecursionPromotionMode,
  RecursionStatusResponse,
} from '../api/types';
import { Badge } from './StatusBadges';

interface RecursionControlPanelProps {
  refreshToken: number;
  onCycleComplete?: () => void;
}

const INTERVAL_PRESETS: Array<{ label: string; sec: number }> = [
  { label: '1m', sec: 60 },
  { label: '5m', sec: 300 },
  { label: '15m', sec: 900 },
  { label: '30m', sec: 1800 },
];

function stageTone(status: 'ok' | 'skipped' | 'error'): 'emerald' | 'slate' | 'rose' {
  if (status === 'ok') return 'emerald';
  if (status === 'error') return 'rose';
  return 'slate';
}

export function RecursionControlPanel({
  refreshToken,
  onCycleComplete,
}: RecursionControlPanelProps) {
  const [status, setStatus] = useState<RecursionStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [togglingLoop, setTogglingLoop] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastRun, setLastRun] = useState<RecursionCycleItem | null>(null);
  const [determinismAudit, setDeterminismAudit] = useState<DeterminismAuditReportItem | null>(null);
  const [intervalSec, setIntervalSec] = useState<number>(300);
  const [promotionMode, setPromotionMode] = useState<RecursionPromotionMode>('auto_quorum');
  const modeInitializedRef = useRef(false);

  const [stages, setStages] = useState<Required<Pick<
    RecursionCycleRequest,
    | 'auto_ingest'
    | 'close_runs'
    | 'synthesize_ideas'
    | 'distill_memory'
    | 'distill_guardrails'
    | 'evolve_ranker'
    | 'calibrate_integrity'
    | 'rerank_inbox'
    | 'sync_literature'
  >>>({
    auto_ingest: true,
    close_runs: true,
    synthesize_ideas: true,
    distill_memory: true,
    distill_guardrails: true,
    evolve_ranker: true,
    calibrate_integrity: true,
    rerank_inbox: true,
    sync_literature: false,
  });

  const loadStatus = useCallback(async (fresh = false) => {
    setError(null);
    try {
      const res = await reishiApi.getRecursionStatus({ cycleLimit: 12, fresh });
      setStatus(res);
      setIntervalSec(res.scheduler.interval_sec || 300);
      if (!modeInitializedRef.current && res.governance?.default_promotion_mode) {
        setPromotionMode(res.governance.default_promotion_mode);
        modeInitializedRef.current = true;
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus(refreshToken > 0);
  }, [loadStatus, refreshToken]);

  const handleRunCycle = async (dryRun = false) => {
    setRunning(true);
    setError(null);
    try {
      const rec = await reishiApi.runRecursionCycle({
        ...stages,
        promotion_mode: promotionMode,
        dry_run: dryRun,
        rollback_watchdog: true,
      });
      setLastRun(rec);
      await loadStatus(true);
      if (!dryRun) {
        onCycleComplete?.();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleVerifyDeterminism = async () => {
    setVerifying(true);
    setError(null);
    try {
      const rep = await reishiApi.verifyRecursionDeterminism();
      setDeterminismAudit(rep);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setVerifying(false);
    }
  };

  const handleToggleAutoLoop = async () => {
    if (!status) return;
    setTogglingLoop(true);
    setError(null);
    try {
      await reishiApi.configureRecursionScheduler({
        ...stages,
        promotion_mode: promotionMode,
        enabled: !status.scheduler.running,
        interval_sec: intervalSec,
        rollback_watchdog: true,
      });
      await loadStatus(true);
      onCycleComplete?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setTogglingLoop(false);
    }
  };

  const toggleStage = (key: keyof typeof stages) => {
    setStages((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  if (loading && !status) {
    return (
      <section className="telemetry-panel p-5">
        <div className="font-mono text-xs text-slate-400">Loading closed-loop recursion telemetry…</div>
      </section>
    );
  }

  if (!status) {
    return error ? (
      <section className="rounded-xl border border-rose-500/30 bg-rose-500/[0.06] p-4 text-xs text-rose-200">
        Recursion status unavailable: {error}
      </section>
    ) : null;
  }

  const p = status.pending_signals;
  const schedulerRunning = status.scheduler.running;

  const pipelineCards = [
    {
      key: 'close_runs' as const,
      title: '1. Close Runs & CPT',
      metric: `${p.unaudited_completed_runs} unaudited · ${p.cpt_lineage_pairs} CPT`,
      desc: 'Skeptic audits + Stage-FLOPs multipliers',
      icon: <ShieldCheck className="h-3.5 w-3.5 text-cyan-300" />,
    },
    {
      key: 'synthesize_ideas' as const,
      title: '2. Feedback -> Ideas',
      metric: `${p.open_incidents} open inc · ${p.queued_ideas} queued`,
      desc: 'Spawn scaling, ablation & fix ideas',
      icon: <Sparkles className="h-3.5 w-3.5 text-amber-300" />,
    },
    {
      key: 'distill_memory' as const,
      title: '3. Distill Memory',
      metric: `${p.distilled_memory_bullets} lessons · ${status.active_harness.version_id}`,
      desc: 'Encode wins & traps into memory.md',
      icon: <Brain className="h-3.5 w-3.5 text-violet-300" />,
    },
    {
      key: 'evolve_ranker' as const,
      title: '4. Evolve Ranker',
      metric: `${p.ranker_training_samples} samples · ${p.harness_versions_count} ver`,
      desc: '>1 SE paired replay + Shuffled Audit',
      icon: <GitBranch className="h-3.5 w-3.5 text-emerald-300" />,
    },
    {
      key: 'calibrate_integrity' as const,
      title: '5. Calibrate & Mine',
      metric: `${p.integrity_feedback_count} fb · ${p.custom_integrity_rules} rules`,
      desc: '2-way calibration + incident rules',
      icon: <Activity className="h-3.5 w-3.5 text-sky-300" />,
    },
    {
      key: 'rerank_inbox' as const,
      title: '6. Live Re-Rank',
      metric: `Active ${status.active_harness.version_id} ranker`,
      desc: 'Surrogate + evolved idea_ranker.py',
      icon: <Zap className="h-3.5 w-3.5 text-[#a6bcff]" />,
    },
  ];

  return (
    <section
      className="telemetry-panel space-y-5 p-5"
      data-testid="recursion-control-panel"
      aria-label="Closed-loop recursion control center"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Repeat
              className={`h-4 w-4 ${schedulerRunning ? 'animate-spin text-violet-300' : 'text-[#93b4ff]'}`}
            />
            <h2 className="text-base font-semibold tracking-tight text-white">
              Closed-Loop Recursion &amp; Feedback Engine
            </h2>
            <Badge tone={schedulerRunning ? 'violet' : 'slate'}>
              {schedulerRunning
                ? `Auto-loop active (${Math.round(status.scheduler.interval_sec)}s)`
                : 'Auto-loop paused'}
            </Badge>
            <Badge tone="emerald">Harness {status.active_harness.version_id}</Badge>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Compounds every run outcome, CPT lineage gain, and incident back into Skeptic audits,
            follow-up hypotheses, Zone-B <span className="font-mono text-slate-200">memory.md</span>,
            and the live <span className="font-mono text-slate-200">scripts/idea_ranker.py</span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex items-center rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5"
            role="group"
            aria-label="Promotion governance mode"
          >
            <button
              type="button"
              data-testid="promotion-mode-auto"
              onClick={() => setPromotionMode('auto_quorum')}
              className={`rounded-md px-2 py-1 font-mono text-[11px] transition ${
                promotionMode === 'auto_quorum'
                  ? 'bg-emerald-500/25 text-emerald-100'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Auto-promote Zone-B edits only when all 6 Checks & Balances pass"
            >
              Auto Quorum
            </button>
            <button
              type="button"
              data-testid="promotion-mode-stage"
              onClick={() => setPromotionMode('stage_only')}
              className={`rounded-md px-2 py-1 font-mono text-[11px] transition ${
                promotionMode === 'stage_only'
                  ? 'bg-amber-500/25 text-amber-100'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="Stage verified Zone-B branches as pending for manual human promotion"
            >
              Stage Only
            </button>
          </div>

          <div className="inline-flex items-center rounded-lg border border-white/[0.08] bg-white/[0.03] p-0.5">
            {INTERVAL_PRESETS.map((preset) => (
              <button
                key={preset.sec}
                type="button"
                onClick={() => setIntervalSec(preset.sec)}
                className={`rounded-md px-2 py-1 font-mono text-[11px] transition ${
                  intervalSec === preset.sec
                    ? 'bg-violet-500/25 text-violet-100'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {preset.label}
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={togglingLoop}
            onClick={() => void handleToggleAutoLoop()}
            data-testid="toggle-auto-loop-btn"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              schedulerRunning
                ? 'border-amber-400/40 bg-amber-500/15 text-amber-100 hover:bg-amber-500/25'
                : 'border-violet-400/40 bg-violet-500/15 text-violet-100 hover:bg-violet-500/25'
            }`}
          >
            {schedulerRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {schedulerRunning ? 'Pause Auto-Loop' : 'Start Auto-Loop'}
          </button>

          <button
            type="button"
            disabled={verifying || running}
            onClick={() => void handleVerifyDeterminism()}
            data-testid="verify-determinism-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-400/35 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-100 transition hover:bg-cyan-500/20 disabled:opacity-50"
            title="Verify hash-chained ledger, Zone-B harness SHA-256 digests, script invariants & 2-pass replay determinism"
          >
            <Fingerprint className={`h-3.5 w-3.5 ${verifying ? 'animate-pulse' : ''}`} />
            {verifying ? 'Verifying…' : 'Verify Determinism'}
          </button>

          <button
            type="button"
            disabled={running}
            onClick={() => void handleRunCycle(true)}
            data-testid="dry-run-recursion-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.1] bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.08] disabled:opacity-50"
          >
            Preview
          </button>

          <button
            type="button"
            disabled={running}
            onClick={() => void handleRunCycle(false)}
            data-testid="run-recursion-cycle-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/40 bg-emerald-500/20 px-3.5 py-1.5 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/30 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${running ? 'animate-spin' : ''}`} />
            {running ? 'Running Cycle…' : 'Run Recursion Cycle'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/[0.08] px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Determinism, Governance & Calibration Telemetry Strip */}
      {(status.input_snapshot_digest ||
        status.governance ||
        (status.prediction_calibration && status.prediction_calibration.n_scored > 0) ||
        (status.idea_source_hit_rates && status.idea_source_hit_rates.length > 0)) && (
        <div
          data-testid="recursion-governance-strip"
          className="flex flex-wrap items-center gap-2 rounded-xl border border-white/[0.08] bg-black/25 px-3.5 py-2.5 font-mono text-[11px] text-slate-300"
        >
          {status.input_snapshot_digest && (
            <span
              data-testid="recursion-snapshot-digest"
              className="inline-flex items-center gap-1.5 rounded-md border border-cyan-500/25 bg-cyan-500/10 px-2 py-0.5 text-cyan-200"
              title={`Canonical SHA-256 input snapshot: ${status.input_snapshot_digest}`}
            >
              <Fingerprint className="h-3 w-3" />
              snap:{status.input_snapshot_digest.slice(0, 12)}
            </span>
          )}
          {status.governance && (
            <>
              <span className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-slate-200">
                <Scale className="h-3 w-3 text-emerald-300" />
                24h promos: {status.governance.promotions_last_24h ?? 0}/
                {status.governance.max_promotions_per_24h ?? 6}
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 ${
                  (status.governance.frozen_protocol_count ?? 0) > 0
                    ? 'border-amber-500/30 bg-amber-500/10 text-amber-200'
                    : 'border-white/[0.08] bg-white/[0.03] text-slate-400'
                }`}
              >
                <Lock className="h-3 w-3" />
                frozen protocols: {status.governance.frozen_protocol_count ?? 0}
              </span>
              {status.governance.ledger_integrity && (
                <span
                  data-testid="recursion-ledger-badge"
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 ${
                    status.governance.ledger_integrity.chain_valid
                      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                      : 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                  }`}
                >
                  ledger:{' '}
                  {status.governance.ledger_integrity.chain_valid
                    ? `valid (${status.governance.ledger_integrity.chained_records} chained)`
                    : 'TAMPERED'}
                </span>
              )}
              {status.governance.harness_digests_verified !== undefined && (
                <span
                  className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 ${
                    status.governance.harness_digests_verified
                      ? 'border-white/[0.08] bg-white/[0.03] text-slate-300'
                      : 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                  }`}
                >
                  digests: {status.governance.harness_digests_verified ? 'verified' : 'CORRUPT'}
                </span>
              )}
              {status.governance.rollback_cooldown_active && (
                <span className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 text-amber-200">
                  rollback cooldown ({status.governance.rollback_cooldown_hours ?? 6}h)
                </span>
              )}
            </>
          )}
          {status.prediction_calibration && status.prediction_calibration.n_scored > 0 && (
            <span
              data-testid="recursion-prediction-calibration"
              className="inline-flex items-center gap-1 rounded-md border border-violet-500/25 bg-violet-500/10 px-2 py-0.5 text-violet-200"
            >
              M_FLOP pred MAE {(status.prediction_calibration.mae_m_flop ?? 0).toFixed(3)} · bias{' '}
              {(status.prediction_calibration.mean_bias_m_flop ?? 0) >= 0 ? '+' : ''}
              {(status.prediction_calibration.mean_bias_m_flop ?? 0).toFixed(3)} (n=
              {status.prediction_calibration.n_scored})
            </span>
          )}
          {status.idea_source_hit_rates &&
            status.idea_source_hit_rates.slice(0, 3).map((src) => (
              <span
                key={src.source}
                className="inline-flex items-center gap-1 rounded-md border border-white/[0.08] bg-white/[0.03] px-2 py-0.5 text-[10px] text-slate-300"
              >
                {src.source}: {(src.hit_rate * 100).toFixed(0)}% (
                {src.priority_adjustment >= 0 ? '+' : ''}
                {src.priority_adjustment.toFixed(1)})
              </span>
            ))}
        </div>
      )}

      {/* 6-Stage Closed-Loop Pipeline Strip (clickable toggles) */}
      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {pipelineCards.map((card) => {
          const enabled = stages[card.key];
          return (
            <button
              key={card.key}
              type="button"
              onClick={() => toggleStage(card.key)}
              className={`group rounded-xl border p-3 text-left transition ${
                enabled
                  ? 'border-white/[0.1] bg-white/[0.03] hover:border-violet-400/40 hover:bg-violet-500/[0.06]'
                  : 'border-white/[0.05] bg-black/20 opacity-55 hover:opacity-80'
              }`}
            >
              <div className="flex items-center justify-between gap-1">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                  {card.icon}
                  {card.title}
                </span>
                <span
                  className={`h-2 w-2 rounded-full ${enabled ? 'bg-emerald-400' : 'bg-slate-600'}`}
                  title={enabled ? 'Enabled in cycle' : 'Disabled in cycle'}
                />
              </div>
              <div className="mt-2 font-mono text-[11px] font-medium text-white">{card.metric}</div>
              <div className="mt-1 text-[10px] leading-snug text-slate-400">{card.desc}</div>
            </button>
          );
        })}
      </div>

      {/* Extra stage toggles: Auto-Ingest + Guardrails Hardening + Adaptive Literature Sync */}
      <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
        <label className="inline-flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            checked={stages.auto_ingest}
            onChange={() => toggleStage('auto_ingest')}
            className="rounded border-white/20 bg-black/30"
          />
          <span>Auto-ingest local/S3 logs before cycle</span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            checked={stages.distill_guardrails}
            onChange={() => toggleStage('distill_guardrails')}
            className="rounded border-white/20 bg-black/30"
          />
          <span>Auto-harden guardrails.md ({p.guardrail_bullets ?? status.active_harness.guardrails.length})</span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            checked={stages.sync_literature}
            onChange={() => toggleStage('sync_literature')}
            className="rounded border-white/20 bg-black/30"
          />
          <span>Adaptive arXiv literature sync</span>
        </label>
        {status.dynamic_literature_queries.length > 0 && (
          <span className="truncate font-mono text-[10px] text-slate-500" title={status.dynamic_literature_queries.join(' | ')}>
            Adaptive query: {status.dynamic_literature_queries[0]}
          </span>
        )}
      </div>

      {/* Live CPT Checkpoint Lineage Gains */}
      {status.cpt_lineage_gains.length > 0 && (
        <div className="rounded-xl border border-violet-500/25 bg-violet-500/[0.06] p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-violet-200">
              Live CPT Checkpoint Compute Multipliers (Stage FLOPs)
            </span>
            <span className="font-mono text-[10px] text-violet-300/80">
              Auto-fed into memory.md &amp; follow-up synthesis
            </span>
          </div>
          <div className="mt-2.5 grid gap-2 md:grid-cols-2">
            {status.cpt_lineage_gains.slice(0, 4).map((g) => (
              <div
                key={`${g.base_checkpoint_id}:${g.eval_suite_id}`}
                data-testid={`cpt-gain-${g.base_checkpoint_id}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.08] bg-black/25 px-3 py-2 text-xs"
              >
                <div className="min-w-0">
                  <div className="truncate font-mono font-medium text-white">
                    {g.base_checkpoint_id}
                  </div>
                  <div className="truncate font-mono text-[11px] text-slate-400">
                    {g.winning_run_id} vs {g.baseline_run_id}
                  </div>
                </div>
                <div className="text-right font-mono">
                  <div className="text-sm font-semibold text-emerald-300">
                    {g.stage_m_flop.toFixed(2)}×
                  </div>
                  <div className="text-[10px] text-slate-400">
                    {g.best_bpb.toFixed(4)} BPB
                    {g.delta_from_step0_bpb !== null
                      ? ` (${g.delta_from_step0_bpb >= 0 ? '+' : ''}${g.delta_from_step0_bpb.toFixed(4)} vs s0)`
                      : ''}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Determinism & Cryptographic Ledger Proof Banner */}
      {determinismAudit && (
        <div
          data-testid="recursion-determinism-audit"
          className={`rounded-xl border p-3.5 text-xs ${
            determinismAudit.all_passed
              ? 'border-cyan-500/30 bg-cyan-500/[0.06]'
              : 'border-rose-500/40 bg-rose-500/[0.08]'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-medium text-white">
              <Fingerprint
                className={`h-4 w-4 shrink-0 ${
                  determinismAudit.all_passed ? 'text-cyan-300' : 'text-rose-400'
                }`}
              />
              <span>{determinismAudit.summary}</span>
            </div>
            <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
              <Badge tone="slate">snap:{determinismAudit.snapshot_digest.slice(0, 12)}</Badge>
              <Badge tone={determinismAudit.ledger.chain_valid ? 'emerald' : 'rose'}>
                chain:{determinismAudit.ledger.chain_valid ? 'intact' : 'BROKEN'}
              </Badge>
              <Badge tone={determinismAudit.harness_digests_verified ? 'emerald' : 'rose'}>
                {determinismAudit.harness_versions_checked} digests
              </Badge>
              <Badge tone={determinismAudit.two_pass_replay_identical ? 'emerald' : 'rose'}>
                2-pass:{determinismAudit.two_pass_replay_identical ? 'identical' : 'DIFF'}
              </Badge>
            </div>
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {determinismAudit.checks.map((chk) => (
              <span
                key={`${chk.scope}-${chk.check_id}`}
                title={chk.summary}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                  chk.passed
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                    : 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                }`}
              >
                {chk.passed ? '✓' : '✗'} {chk.check_id}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Latest Run Detail Banner */}
      {lastRun && (
        <div
          data-testid="recursion-last-run"
          className="rounded-xl border border-emerald-500/30 bg-emerald-500/[0.06] p-3.5 text-xs"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 font-medium text-emerald-200">
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
              <span>
                {lastRun.dry_run ? 'Preview ' : ''}Cycle <span className="font-mono">{lastRun.cycle_id}</span>:{' '}
                <span className="font-mono">{lastRun.harness_version_before}</span>
                <ArrowRight className="mx-1 inline h-3 w-3" />
                <span className="font-mono font-semibold text-white">{lastRun.harness_version_after}</span>
              </span>
            </div>
            <div className="flex flex-wrap gap-1.5 font-mono text-[11px]">
              {lastRun.promotion_mode && (
                <Badge tone={lastRun.promotion_mode === 'stage_only' ? 'amber' : 'slate'}>
                  {lastRun.promotion_mode}
                </Badge>
              )}
              {lastRun.input_snapshot_digest && (
                <Badge tone="slate">
                  snap:{lastRun.input_snapshot_digest.slice(0, 8)}
                  {lastRun.output_snapshot_digest &&
                  lastRun.output_snapshot_digest !== lastRun.input_snapshot_digest
                    ? `→${lastRun.output_snapshot_digest.slice(0, 8)}`
                    : ''}
                </Badge>
              )}
              {lastRun.noop_skipped && <Badge tone="slate">no-op skipped</Badge>}
              {lastRun.external_mutation_detected && <Badge tone="cyan">external Δ</Badge>}
              {lastRun.record_hash && (
                <Badge tone="slate">hash:{lastRun.record_hash.slice(0, 8)}</Badge>
              )}
              <Badge tone="cyan">audited {lastRun.runs_skeptic_audited}</Badge>
              <Badge tone="amber">ideas +{lastRun.ideas_synthesized}</Badge>
              <Badge tone="violet">reranked {lastRun.ideas_reranked}</Badge>
              {lastRun.memory_promoted && <Badge tone="emerald">memory promoted</Badge>}
              {lastRun.guardrails_promoted && <Badge tone="emerald">guardrails promoted</Badge>}
              {lastRun.ranker_promoted && <Badge tone="emerald">ranker promoted</Badge>}
              {(lastRun.approval_requests_created?.length ?? 0) > 0 && (
                <Badge tone="amber">
                  staged for review ({lastRun.approval_requests_created?.length})
                </Badge>
              )}
              {lastRun.harness_rolled_back && <Badge tone="rose">rolled back</Badge>}
            </div>
          </div>

          {lastRun.oos_ranker_audit && (
            <div
              data-testid="recursion-oos-audit"
              className="mt-2.5 flex flex-wrap items-center gap-2 rounded-lg border border-white/[0.08] bg-black/25 px-2.5 py-1.5 font-mono text-[11px] text-slate-200"
            >
              <span className="text-emerald-300">
                {lastRun.oos_ranker_audit.k_folds}-Fold OOS: {lastRun.oos_ranker_audit.oos_delta >= 0 ? '+' : ''}
                {lastRun.oos_ranker_audit.oos_delta.toFixed(4)} (z={lastRun.oos_ranker_audit.oos_z.toFixed(2)})
              </span>
              <span className="text-slate-400">
                overfit_gap={lastRun.oos_ranker_audit.overfit_gap.toFixed(4)}
              </span>
              {lastRun.oos_ranker_audit.temporal_oos_delta !== undefined &&
                lastRun.oos_ranker_audit.temporal_oos_delta !== null && (
                  <span className="text-sky-300">
                    temporal={lastRun.oos_ranker_audit.temporal_oos_delta >= 0 ? '+' : ''}
                    {lastRun.oos_ranker_audit.temporal_oos_delta.toFixed(4)}
                  </span>
                )}
              {lastRun.oos_ranker_audit.permutation_p_value !== undefined &&
                lastRun.oos_ranker_audit.permutation_p_value !== null && (
                  <span className="text-amber-300">
                    perm_p={lastRun.oos_ranker_audit.permutation_p_value.toFixed(4)} (B=
                    {lastRun.oos_ranker_audit.n_permutations ?? 0})
                  </span>
                )}
              <span className="text-cyan-300">
                det:{lastRun.oos_ranker_audit.deterministic_verified ? 'verified' : 'FAILED'}
              </span>
              <span className="text-slate-400">
                id_diff={lastRun.oos_ranker_audit.id_invariance_max_diff.toExponential(1)}
              </span>
              {lastRun.oos_ranker_audit.order_invariance_max_diff !== undefined && (
                <span className="text-slate-400">
                  order_diff={lastRun.oos_ranker_audit.order_invariance_max_diff.toExponential(1)}
                </span>
              )}
              {lastRun.oos_ranker_audit.adversarial_inputs_passed !== undefined && (
                <span
                  className={
                    lastRun.oos_ranker_audit.adversarial_inputs_passed
                      ? 'text-emerald-300'
                      : 'text-rose-300'
                  }
                >
                  adv:{lastRun.oos_ranker_audit.adversarial_inputs_passed ? 'ok' : 'FAIL'}
                </span>
              )}
              {lastRun.oos_ranker_audit.shadow_rank_spearman !== null && (
                <span className="text-violet-300">
                  shadow_rho={lastRun.oos_ranker_audit.shadow_rank_spearman.toFixed(3)}
                </span>
              )}
            </div>
          )}

          {lastRun.checks_and_balances && lastRun.checks_and_balances.length > 0 && (
            <div
              data-testid="recursion-checks-and-balances"
              className="mt-2.5 space-y-1.5 rounded-lg border border-white/[0.08] bg-black/25 p-2.5"
            >
              <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                <ShieldAlert className="h-3 w-3 text-emerald-300" />
                Checks &amp; Balances Quorum (
                {lastRun.checks_and_balances.filter((c) => c.passed).length}/
                {lastRun.checks_and_balances.length} passed)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {lastRun.checks_and_balances.map((chk, idx) => (
                  <span
                    key={`${chk.scope}-${chk.check_id}-${idx}`}
                    title={chk.summary}
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[10px] ${
                      chk.passed
                        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                        : 'border-rose-500/40 bg-rose-500/15 text-rose-200'
                    }`}
                  >
                    {chk.passed ? '✓' : '✗'} {chk.scope}:{chk.check_id}
                  </span>
                ))}
              </div>
            </div>
          )}

          <ul className="mt-2.5 space-y-1">
            {lastRun.stages.map((st) => (
              <li key={st.stage} className="flex items-start gap-2 text-[11px] text-slate-300">
                <Badge tone={stageTone(st.status)}>{st.stage}</Badge>
                <span>{st.summary}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Recent Recursion Cycles History */}
      {status.recent_cycles.length > 0 && (
        <div className="space-y-2">
          <div className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
            Recent Closed-Loop Cycles ({status.recent_cycles.length})
          </div>
          <div className="max-h-56 space-y-1.5 overflow-y-auto pr-1">
            {status.recent_cycles.slice(0, 8).map((c) => (
              <div
                key={c.cycle_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-[11px]"
              >
                <div className="flex flex-wrap items-center gap-2 font-mono">
                  <span className="text-slate-200">{c.cycle_id}</span>
                  <Badge tone="slate">{c.trigger}</Badge>
                  <span className="text-violet-200">
                    {c.harness_version_before} → {c.harness_version_after}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400">
                  {c.promotion_mode && <Badge tone="slate">{c.promotion_mode}</Badge>}
                  {c.noop_skipped && <Badge tone="slate">no-op</Badge>}
                  {c.record_hash && (
                    <span className="text-slate-500" title={`SHA-256 record hash: ${c.record_hash}`}>
                      #{c.record_hash.slice(0, 8)}
                    </span>
                  )}
                  {c.checks_and_balances && c.checks_and_balances.length > 0 && (
                    <Badge
                      tone={
                        c.checks_and_balances.every((chk) => chk.passed) ? 'emerald' : 'amber'
                      }
                    >
                      quorum {c.checks_and_balances.filter((chk) => chk.passed).length}/
                      {c.checks_and_balances.length}
                    </Badge>
                  )}
                  <span>audited:{c.runs_skeptic_audited}</span>
                  <span>ideas:+{c.ideas_synthesized}</span>
                  <span>reranked:{c.ideas_reranked}</span>
                  <span>cal:{c.integrity_calibrations}</span>
                  <span>rules:+{c.custom_rules_mined}</span>
                  {c.errors.length > 0 && <Badge tone="rose">{c.errors.length} err</Badge>}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
