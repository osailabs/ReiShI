import { useCallback, useEffect, useState, type ReactNode } from 'react';
import {
  Activity,
  Archive,
  BookOpen,
  LineChart,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  TrendingDown,
} from 'lucide-react';
import { ACTIVE_TAB_STORAGE_KEY, syncFetchIdentity } from './api/cache';
import { reishiApi } from './api/client';
import type { HealthResponse, IntegrityReportResponse } from './api/types';
import { ApprovalsDrawer } from './components/ApprovalsDrawer';
import { AutoIngestModal } from './components/AutoIngestModal';
import { DatasetExportModal } from './components/DatasetExportModal';
import { ErrorBanner } from './components/ErrorBanner';
import { TopStatusBar } from './components/TopStatusBar';
import { ArchiveView } from './views/ArchiveView';
import { AuditInfraView } from './views/AuditInfraView';
import { FrontierView } from './views/FrontierView';
import { IncidentsView } from './views/IncidentsView';
import { IntegrityView } from './views/IntegrityView';
import { MonorepoView } from './views/MonorepoView';
import { NotebooksView } from './views/NotebooksView';
import { RunsView } from './views/RunsView';

export type TabId =
  | 'frontier'
  | 'monorepo'
  | 'archive'
  | 'runs'
  | 'incidents'
  | 'integrity'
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
  { id: 'integrity', label: 'Integrity', icon: <ScanSearch className="h-3.5 w-3.5" /> },
  { id: 'notebooks', label: 'Notebooks', icon: <BookOpen className="h-3.5 w-3.5" /> },
  { id: 'audit', label: 'Sealed Audit & Infra', icon: <ShieldCheck className="h-3.5 w-3.5" /> },
];

const VALID_TAB_IDS = new Set<TabId>(NAV_ITEMS.map((item) => item.id));

function readInitialTab(): TabId {
  syncFetchIdentity();
  try {
    const saved = window.sessionStorage.getItem(ACTIVE_TAB_STORAGE_KEY);
    if (saved && VALID_TAB_IDS.has(saved as TabId)) {
      return saved as TabId;
    }
  } catch {
    // Ignore storage access errors in private mode / sandboxed iframes
  }
  return 'frontier';
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>(readInitialTab);
  const [health, setHealth] = useState<HealthResponse | null>(() =>
    reishiApi.peekCache<HealthResponse>('/api/health'),
  );
  const [connected, setConnected] = useState<boolean>(
    () => reishiApi.peekCache<HealthResponse>('/api/health')?.status === 'ok',
  );
  const [healthLoading, setHealthLoading] = useState<boolean>(
    () => reishiApi.peekCache<HealthResponse>('/api/health') === null,
  );
  const [healthError, setHealthError] = useState<string | null>(null);
  const [integritySummary, setIntegritySummary] = useState<IntegrityReportResponse | null>(() =>
    reishiApi.peekCache<IntegrityReportResponse>('/api/integrity/report'),
  );
  const [refreshToken, setRefreshToken] = useState(0);
  const [approvalsOpen, setApprovalsOpen] = useState(false);
  const [autoIngestOpen, setAutoIngestOpen] = useState(false);
  const [datasetExportOpen, setDatasetExportOpen] = useState(false);

  useEffect(() => {
    try {
      window.sessionStorage.setItem(ACTIVE_TAB_STORAGE_KEY, activeTab);
    } catch {
      // Ignore storage write errors
    }
  }, [activeTab]);

  const fetchIntegritySummary = useCallback(async () => {
    const res = await reishiApi.getIntegrityReport().catch(() => null);
    setIntegritySummary(res);
  }, []);

  const fetchHealth = useCallback(async (opts?: { fresh?: boolean }) => {
    if (!opts?.fresh && reishiApi.peekCache<HealthResponse>('/api/health') === null) {
      setHealthLoading(true);
    }
    setHealthError(null);
    try {
      const res = await reishiApi.getHealth({ fresh: opts?.fresh });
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
    void fetchIntegritySummary();
  }, [fetchHealth, fetchIntegritySummary]);

  const handleGlobalRefresh = useCallback(() => {
    reishiApi.clearCache();
    void reishiApi.forceRefreshTelemetry().catch(() => null);
    void fetchHealth();
    void fetchIntegritySummary();
    setRefreshToken((prev) => prev + 1);
  }, [fetchHealth, fetchIntegritySummary]);

  const handleApprovalDecisionComplete = useCallback(() => {
    void fetchHealth({ fresh: true });
    void fetchIntegritySummary();
    setRefreshToken((prev) => prev + 1);
  }, [fetchHealth, fetchIntegritySummary]);

  return (
    <div className="min-h-screen telemetry-grid-bg text-slate-100">
      <TopStatusBar
        health={health}
        connected={connected}
        loading={healthLoading}
        onRefresh={handleGlobalRefresh}
        onOpenAutoIngest={() => setAutoIngestOpen(true)}
        onOpenDatasetExport={() => setDatasetExportOpen(true)}
        integritySummary={integritySummary}
        onOpenIntegrity={() => setActiveTab('integrity')}
        onOpenApprovals={() => setApprovalsOpen(true)}
      />

      {/* Sleek Editorial Navigation Strip */}
      <nav
        aria-label="Primary views"
        className="border-b border-white/[0.06] bg-[#06070a]/85 backdrop-blur-md"
      >
        <div className="mx-auto flex max-w-[1600px] items-center gap-1 overflow-x-auto px-4 py-1.5 sm:px-6">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setActiveTab(item.id)}
                className={`inline-flex shrink-0 items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? 'bg-white/[0.08] text-white ring-1 ring-white/[0.12]'
                    : 'text-slate-400 hover:bg-white/[0.03] hover:text-slate-200'
                }`}
              >
                <span className={active ? 'text-[#93b4ff]' : 'text-slate-500'}>{item.icon}</span>
                {item.label}
              </button>
            );
          })}
        </div>
      </nav>

      <main className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6">
        {healthError && (
          <div className="mb-5">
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
        {activeTab === 'integrity' && (
          <IntegrityView refreshToken={refreshToken} onReportUpdated={setIntegritySummary} />
        )}
        {activeTab === 'notebooks' && <NotebooksView refreshToken={refreshToken} />}
        {activeTab === 'audit' && <AuditInfraView refreshToken={refreshToken} />}
      </main>

      <ApprovalsDrawer
        open={approvalsOpen}
        onClose={() => setApprovalsOpen(false)}
        onDecisionComplete={handleApprovalDecisionComplete}
      />
      <AutoIngestModal
        open={autoIngestOpen}
        onClose={() => setAutoIngestOpen(false)}
        onIngested={handleGlobalRefresh}
      />
      <DatasetExportModal
        open={datasetExportOpen}
        onClose={() => setDatasetExportOpen(false)}
      />
    </div>
  );
}
