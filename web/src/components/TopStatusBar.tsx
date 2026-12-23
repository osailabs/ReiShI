import { Activity, Database, RefreshCw, ShieldCheck, Wifi, WifiOff } from 'lucide-react';
import type { HealthResponse } from '../api/types';
import { Badge } from './StatusBadges';

interface TopStatusBarProps {
  health: HealthResponse | null;
  connected: boolean;
  loading: boolean;
  onRefresh: () => void;
}

export function TopStatusBar({ health, connected, loading, onRefresh }: TopStatusBarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800/90 bg-obsidian-950/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 font-mono text-sm font-bold text-cyan-300">
              R
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-sm font-bold tracking-wider text-slate-100">
                  ReiShI
                </span>
                {health?.lab_name && (
                  <span className="border-l border-slate-700 pl-2 text-xs font-medium text-slate-400">
                    {health.lab_name}
                  </span>
                )}
              </div>
              <div className="font-mono text-[10px] tracking-wide text-slate-500 uppercase">
                Autonomous ML Research Telemetry Console
              </div>
            </div>
          </div>

          {health && (
            <div className="hidden items-center gap-2 md:flex">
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

        <div className="flex flex-wrap items-center gap-3">
          {health && (
            <div className="hidden items-center gap-3 rounded-lg border border-slate-800/80 bg-obsidian-900 px-3 py-1 font-mono text-[11px] tabular-nums lg:flex">
              <span className="text-slate-400">
                EXP <strong className="text-slate-100">{health.experiment_count}</strong>
              </span>
              <span className="text-slate-700">|</span>
              <span className="text-slate-400">
                RUNS <strong className="text-slate-100">{health.run_count}</strong>
              </span>
              <span className="text-slate-700">|</span>
              <span className="text-slate-400">
                INC <strong className="text-slate-100">{health.incident_count}</strong>
              </span>
              <span className="text-slate-700">|</span>
              <span className="text-slate-400">
                NB <strong className="text-slate-100">{health.notebook_count}</strong>
              </span>
            </div>
          )}

          <div
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] ${
              connected
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                : 'border-rose-500/40 bg-rose-500/10 text-rose-300'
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
