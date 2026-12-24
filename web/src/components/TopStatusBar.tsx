import {
  Activity,
  Database,
  Download,
  RefreshCw,
  ShieldCheck,
  Upload,
  Wifi,
  WifiOff,
} from 'lucide-react';
import type { HealthResponse } from '../api/types';
import { Badge } from './StatusBadges';

interface TopStatusBarProps {
  health: HealthResponse | null;
  connected: boolean;
  loading: boolean;
  onRefresh: () => void;
  onOpenAutoIngest: () => void;
  onOpenDatasetExport: () => void;
}

export function TopStatusBar({
  health,
  connected,
  loading,
  onRefresh,
  onOpenAutoIngest,
  onOpenDatasetExport,
}: TopStatusBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.075] bg-[#040507]/90 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        {/* Brand + Mode Pills */}
        <div className="flex items-center gap-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-[#93b4ff]/25 bg-black p-0.5 shadow-inner shadow-[#93b4ff]/15">
              <img
                src="/reishi-logo.png"
                alt="ReiShI logo"
                className="h-full w-full rounded-[6px] object-contain"
              />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-sm font-semibold tracking-[0.06em] text-white">
                  ReiShI
                </span>
                {health?.lab_name && (
                  <span className="border-l border-white/10 pl-2 text-xs font-medium text-slate-400">
                    {health.lab_name}
                  </span>
                )}
              </div>
              <div className="font-mono text-[9.5px] tracking-[0.12em] text-slate-500 uppercase">
                RSI Pretraining Control &amp; Telemetry
              </div>
            </div>
          </div>

          {health && (
            <div className="hidden items-center gap-1.5 md:flex">
              <Badge tone={health.storage_mode === 'remote' ? 'violet' : 'cyan'}>
                <Database className="h-3 w-3" />
                {health.storage_mode}
              </Badge>
              <Badge tone={health.autonomous_mode ? 'emerald' : 'amber'}>
                <Activity className="h-3 w-3" />
                {health.autonomous_mode ? 'autonomous' : 'supervised'}
              </Badge>
              {health.human_admin_enabled && (
                <Badge tone="blue">
                  <ShieldCheck className="h-3 w-3" />
                  admin enabled
                </Badge>
              )}
            </div>
          )}
        </div>

        {/* Metrics + Quick RSI Actions */}
        <div className="flex flex-wrap items-center gap-2">
          {health && (
            <div className="hidden items-center gap-3 rounded-lg border border-white/[0.075] bg-[#090b0f] px-3 py-1.5 font-mono text-[10.5px] tabular-nums xl:flex">
              <span className="text-slate-500">
                EXP <strong className="ml-0.5 text-slate-100">{health.experiment_count}</strong>
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span className="text-slate-500">
                RUNS <strong className="ml-0.5 text-slate-100">{health.run_count}</strong>
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span className="text-slate-500">
                INC <strong className="ml-0.5 text-slate-100">{health.incident_count}</strong>
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span className="text-slate-500">
                NB <strong className="ml-0.5 text-slate-100">{health.notebook_count}</strong>
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={onOpenAutoIngest}
            data-testid="open-auto-ingest-btn"
            className="telemetry-btn-secondary"
          >
            <Upload className="h-3.5 w-3.5 text-[#93b4ff]" />
            Auto-Ingest
          </button>

          <button
            type="button"
            onClick={onOpenDatasetExport}
            data-testid="open-dataset-export-btn"
            className="telemetry-btn-subtle"
          >
            <Download className="h-3.5 w-3.5" />
            Export Dataset
          </button>

          <div
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 font-mono text-[10.5px] ${
              connected
                ? 'border-emerald-500/30 bg-emerald-500/[0.08] text-emerald-300'
                : 'border-rose-500/30 bg-rose-500/[0.08] text-rose-300'
            }`}
          >
            {connected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
            {connected ? 'Live' : 'Offline'}
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="telemetry-btn-secondary"
            aria-label="Refresh dashboard"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>
    </header>
  );
}
