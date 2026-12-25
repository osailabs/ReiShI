import {
  Bell,
  ChevronDown,
  Download,
  RefreshCw,
  Repeat,
  ShieldAlert,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import { Popover } from './Popover';
import type { HealthResponse } from '../api/types';

export interface TopIntegritySummary {
  overall_trust_score: number;
  critical_count: number;
  warning_count: number;
  suspect_count?: number;
  flagged_count?: number;
}

export interface TopRecursionSummary {
  harnessVersion: string;
  schedulerRunning: boolean;
  cyclesCompleted: number;
}

interface TopStatusBarProps {
  health: HealthResponse | null;
  connected: boolean;
  loading: boolean;
  onRefresh: () => void;
  onOpenAutoIngest: () => void;
  onOpenDatasetExport: () => void;
  integritySummary?: TopIntegritySummary | null;
  onOpenIntegrity?: () => void;
  onOpenApprovals?: () => void;
  recursionSummary?: TopRecursionSummary | null;
  onOpenRecursion?: () => void;
}

export function TopStatusBar({
  health,
  connected,
  loading,
  onRefresh,
  onOpenAutoIngest,
  onOpenDatasetExport,
  integritySummary,
  onOpenIntegrity,
  onOpenApprovals,
  recursionSummary,
  onOpenRecursion,
}: TopStatusBarProps) {
  const pendingApprovalsCount = health?.pending_approvals_count ?? 0;
  const trustScoreRounded =
    integritySummary !== undefined && integritySummary !== null
      ? Math.round(integritySummary.overall_trust_score)
      : null;
  const trustToneClass =
    integritySummary && integritySummary.critical_count > 0
      ? 'border-rose-500/35 bg-rose-500/[0.1] text-rose-200 hover:bg-rose-500/[0.18]'
      : integritySummary && integritySummary.warning_count > 0
        ? 'border-amber-500/35 bg-amber-500/[0.1] text-amber-200 hover:bg-amber-500/[0.18]'
        : 'border-emerald-500/35 bg-emerald-500/[0.1] text-emerald-200 hover:bg-emerald-500/[0.18]';
  const trustLabel =
    integritySummary && trustScoreRounded !== null
      ? integritySummary.critical_count > 0
        ? `Trust ${trustScoreRounded}% · ${integritySummary.critical_count} critical`
        : integritySummary.warning_count > 0
          ? `Trust ${trustScoreRounded}% · ${integritySummary.warning_count} warn`
          : `Trust ${trustScoreRounded}%`
      : null;
  return (
    <header className="border-b border-white/[0.07] bg-[#101219]">
      <div className="page-width flex min-h-16 items-center justify-between gap-2 py-3">
        <div className="flex min-w-0 items-center gap-2.5">
          <img
            src="/reishi-logo.png"
            alt=""
            className="h-9 w-9 shrink-0 rounded-lg mix-blend-screen"
          />
          <span className="text-xl font-semibold tracking-[-0.045em] text-white">ReiShI</span>
          <Popover
            label="Lab status"
            align="left"
            className="lab-status"
            trigger={
              <>
                <span className="hidden max-w-36 truncate text-sm font-medium text-slate-300 md:block">
                  {health?.lab_name}
                </span>
                <span
                  role="status"
                  className={`inline-flex items-center gap-2 text-xs font-medium ${loading ? 'text-slate-400' : connected ? 'text-emerald-300' : 'text-rose-300'}`}
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-current shadow-[0_0_7px_currentColor]" />
                  <span className="max-lg:sr-only">
                    {loading ? 'Connecting' : connected ? 'Live' : 'Offline'}
                  </span>
                </span>
                <ChevronDown size={14} className="text-slate-400" />
              </>
            }
          >
            {health ? (
              <dl className="metric-list">
                <div>
                  <dt>Storage</dt>
                  <dd>{health.storage_mode}</dd>
                </div>
                <div>
                  <dt>Mode</dt>
                  <dd>{health.autonomous_mode ? 'autonomous' : 'supervised'}</dd>
                </div>
                <div>
                  <dt>Admin access</dt>
                  <dd>{health.human_admin_enabled ? 'enabled' : 'disabled'}</dd>
                </div>
                <div className="border-t border-white/10 pt-3">
                  <dt>Experiments</dt>
                  <dd>{health.experiment_count}</dd>
                </div>
                <div>
                  <dt>Runs</dt>
                  <dd>{health.run_count}</dd>
                </div>
                <div>
                  <dt>Incidents</dt>
                  <dd>{health.incident_count}</dd>
                </div>
                <div>
                  <dt>Notebooks</dt>
                  <dd>{health.notebook_count}</dd>
                </div>
              </dl>
            ) : loading ? (
              'Connecting to lab…'
            ) : (
              'Lab status unavailable'
            )}
          </Popover>
        </div>

        <div className="flex items-center gap-1 sm:gap-2.5">
          {recursionSummary && onOpenRecursion && (
            <button
              type="button"
              onClick={onOpenRecursion}
              data-testid="top-recursion-pill"
              title={`Zone-B Harness ${recursionSummary.harnessVersion} · Auto-loop ${recursionSummary.schedulerRunning ? 'running' : 'paused'} · Open Self-Improve`}
              className={`flex h-9 items-center gap-1.5 rounded-lg border px-2 font-mono text-xs font-medium transition sm:px-2.5 ${
                recursionSummary.schedulerRunning
                  ? 'border-violet-400/40 bg-violet-500/15 text-violet-100 hover:bg-violet-500/25'
                  : 'border-white/[0.1] bg-white/[0.04] text-slate-300 hover:bg-white/[0.08]'
              }`}
            >
              <Repeat
                size={14}
                className={recursionSummary.schedulerRunning ? 'animate-spin text-violet-300' : 'text-slate-400'}
              />
              <span className="hidden lg:inline">
                Loop {recursionSummary.harnessVersion}
                {recursionSummary.schedulerRunning ? ' · Auto' : ''}
              </span>
            </button>
          )}
          {integritySummary && trustLabel && (
            <button
              type="button"
              onClick={onOpenIntegrity}
              data-testid="top-trust-pill"
              title={`${trustLabel} · Open integrity report`}
              aria-label={trustLabel}
              className={`flex h-9 items-center gap-2 rounded-lg px-2 text-xs font-medium transition sm:px-2.5 ${trustToneClass}`}
            >
              {integritySummary.critical_count > 0 || integritySummary.warning_count > 0 ? (
                <ShieldAlert size={16} />
              ) : (
                <ShieldCheck size={16} />
              )}
              <span className="hidden lg:inline">{trustLabel}</span>
            </button>
          )}
          <button
            type="button"
            onClick={onOpenApprovals}
            data-testid="open-approvals-btn"
            title="Open approvals"
            aria-label={`Approvals${health ? ' (' + pendingApprovalsCount + ')' : ''}`}
            className={`inline-flex h-9 items-center gap-1.5 rounded-lg px-1.5 text-[13px] font-medium transition hover:bg-white/[0.06] sm:px-2.5 ${pendingApprovalsCount > 0 ? 'text-amber-200' : 'text-slate-200'}`}
          >
            <Bell size={16} />
            <span className="hidden sm:block">Approvals</span>
            {health && (
              <span
                data-testid="pending-approvals-count"
                className={`rounded-md px-1.5 text-[11px] font-semibold leading-[18px] tabular-nums ${pendingApprovalsCount > 0 ? 'bg-amber-300/15 text-amber-300' : 'bg-white/[0.07] text-slate-400'}`}
              >
                {pendingApprovalsCount}
              </span>
            )}
          </button>
          <div className="mx-1 hidden h-5 w-px bg-white/10 sm:block" />
          <button
            type="button"
            onClick={onOpenAutoIngest}
            data-testid="open-auto-ingest-btn"
            title="Auto-Ingest"
            aria-label="Auto-Ingest"
            className="telemetry-btn-secondary header-action"
          >
            <Upload size={15} />
            <span className="hidden sm:block">Auto-Ingest</span>
          </button>
          <button
            type="button"
            onClick={onOpenDatasetExport}
            data-testid="open-dataset-export-btn"
            title="Export Dataset"
            aria-label="Export Dataset"
            className="telemetry-btn-primary header-action"
          >
            <Download size={15} />
            <span className="hidden sm:block">Export Dataset</span>
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="icon-btn"
            aria-label="Refresh dashboard"
            title="Refresh dashboard"
          >
            <RefreshCw size={16} className={loading ? 'animate-spin' : ''} />
          </button>
        </div>
      </div>
    </header>
  );
}
