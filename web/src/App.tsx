import { useCallback, useEffect, useState, type ReactNode } from 'react';
import {
  Activity,
  Archive,
  BookOpen,
  LineChart,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
} from 'lucide-react';
import { reishiApi } from './api/client';
import type { HealthResponse } from './api/types';
import { ErrorBanner } from './components/ErrorBanner';
import { TopStatusBar } from './components/TopStatusBar';
import { ArchiveView } from './views/ArchiveView';
import { AuditInfraView } from './views/AuditInfraView';
import { FrontierView } from './views/FrontierView';
import { IncidentsView } from './views/IncidentsView';
import { MonorepoView } from './views/MonorepoView';
import { NotebooksView } from './views/NotebooksView';
import { RunsView } from './views/RunsView';

export type TabId =
  | 'frontier'
  | 'monorepo'
  | 'archive'
  | 'runs'
  | 'incidents'
  | 'notebooks'
  | 'audit';

interface NavItem {
  id: TabId;
  label: string;
  icon: ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'frontier', label: 'Frontier', icon: <TrendingDown className="h-3.5 w-3.5" /> },
  { id: 'monorepo', label: 'Monorepo Log-PPL', icon: <LineChart className="h-3.5 w-3.5" /> },
  { id: 'archive', label: 'Archive & Ideas', icon: <Archive className="h-3.5 w-3.5" /> },
  { id: 'runs', label: 'Runs & Telemetry', icon: <Activity className="h-3.5 w-3.5" /> },
  { id: 'incidents', label: 'Incidents', icon: <ShieldAlert className="h-3.5 w-3.5" /> },
  { id: 'notebooks', label: 'Notebooks', icon: <BookOpen className="h-3.5 w-3.5" /> },
  { id: 'audit', label: 'Sealed Audit & Infra', icon: <ShieldCheck className="h-3.5 w-3.5" /> },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('frontier');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connected, setConnected] = useState(false);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);

  const fetchHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const res = await reishiApi.getHealth();
      setHealth(res);
      setConnected(res.status === 'ok');
    } catch (err) {
      setConnected(false);
      setHealthError(err instanceof Error ? err.message : String(err));
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchHealth();
  }, [fetchHealth]);

  const handleGlobalRefresh = () => {
    void fetchHealth();
    setRefreshToken((prev) => prev + 1);
  };

  return (
    <div className="min-h-screen bg-obsidian-950 telemetry-grid-bg text-slate-100">
      <TopStatusBar
        health={health}
        connected={connected}
        loading={healthLoading}
        onRefresh={handleGlobalRefresh}
      />

      {/* Navigation Tabs */}
      <nav
        aria-label="Primary views"
        className="border-b border-slate-800/80 bg-obsidian-900/75 backdrop-blur"
      >
        <div className="mx-auto flex max-w-[1600px] gap-1 overflow-x-auto px-4 sm:px-6">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveTab(item.id)}
                className={`inline-flex shrink-0 items-center gap-2 border-b-2 px-3.5 py-2.5 text-xs font-medium transition ${
                  active
                    ? 'border-cyan-400 text-cyan-200'
                    : 'border-transparent text-slate-400 hover:border-slate-700 hover:text-slate-200'
                }`}
              >
                {item.icon}
                {item.label}
              </button>
            );
          })}
        </div>
      </nav>

      <main className="mx-auto max-w-[1600px] px-4 py-5 sm:px-6">
        {healthError && (
          <div className="mb-4">
            <ErrorBanner
              title="Backend Health Check Failed (/api/health)"
              message={healthError}
              onRetry={handleGlobalRefresh}
            />
          </div>
        )}

        {activeTab === 'frontier' && <FrontierView refreshToken={refreshToken} />}
        {activeTab === 'monorepo' && <MonorepoView refreshToken={refreshToken} />}
        {activeTab === 'archive' && <ArchiveView refreshToken={refreshToken} />}
        {activeTab === 'runs' && <RunsView refreshToken={refreshToken} />}
        {activeTab === 'incidents' && <IncidentsView refreshToken={refreshToken} />}
        {activeTab === 'notebooks' && <NotebooksView refreshToken={refreshToken} />}
        {activeTab === 'audit' && <AuditInfraView refreshToken={refreshToken} />}
      </main>
    </div>
  );
}
