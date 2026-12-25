import { useCallback, useEffect, useState, type ReactNode } from 'react';
import {
  Activity,
  Archive,
  BookOpen,
  ChevronDown,
  GitBranch,
  LineChart,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  TrendingDown,
} from 'lucide-react';
import { ACTIVE_TAB_STORAGE_KEY, syncFetchIdentity } from './api/cache';
import { reishiApi } from './api/client';
import type {
  HealthResponse,
  IntegrityReportResponse,
  RecursionStatusResponse,
} from './api/types';
import { ApprovalsDrawer } from './components/ApprovalsDrawer';
import { AutoIngestModal } from './components/AutoIngestModal';
import { DatasetExportModal } from './components/DatasetExportModal';
import { ErrorBanner } from './components/ErrorBanner';
import { TopStatusBar } from './components/TopStatusBar';
import { ArchiveView } from './views/ArchiveView';
import { AuditInfraView } from './views/AuditInfraView';
import { FrontierView } from './views/FrontierView';
import { HarnessView } from './views/HarnessView';
import { IncidentsView } from './views/IncidentsView';
import { IntegrityView } from './views/IntegrityView';
import { LiteratureView } from './views/LiteratureView';
import { MonorepoView } from './views/MonorepoView';
import { NotebooksView } from './views/NotebooksView';
import { RunsView } from './views/RunsView';

export type TabId =
  | 'frontier'
  | 'monorepo'
  | 'archive'
  | 'literature'
  | 'runs'
  | 'incidents'
  | 'integrity'
  | 'harness'
  | 'notebooks'
  | 'audit';

interface NavItem {
  id: TabId;
  label: string;
  icon: ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'frontier', label: 'Frontier', icon: <TrendingDown className="h-4 w-4" /> },
  { id: 'monorepo', label: 'Monorepo Log-PPL', icon: <LineChart className="h-4 w-4" /> },
  { id: 'archive', label: 'Archive & Ideas', icon: <Archive className="h-4 w-4" /> },
  { id: 'literature', label: 'Papers & Mix', icon: <Sparkles className="h-4 w-4" /> },
  { id: 'runs', label: 'Runs & Telemetry', icon: <Activity className="h-4 w-4" /> },
  { id: 'incidents', label: 'Incidents', icon: <ShieldAlert className="h-4 w-4" /> },
  { id: 'integrity', label: 'Integrity', icon: <ScanSearch className="h-4 w-4" /> },
  { id: 'harness', label: 'Self-Improve', icon: <GitBranch className="h-4 w-4" /> },
  { id: 'notebooks', label: 'Notebooks', icon: <BookOpen className="h-4 w-4" /> },
  { id: 'audit', label: 'Sealed Audit & Infra', icon: <ShieldCheck className="h-4 w-4" /> },
];

const VIEW_TITLES: Record<Exclude<TabId, 'frontier'>, string> = {
  monorepo: 'Monorepo log-perplexity',
  archive: 'Research archive',
  literature: 'Academic papers & idea synthesis',
  runs: 'Runs & telemetry',
  incidents: 'Incident log',
  integrity: 'Research integrity',
  harness: 'Zone-B self-improving harness',
  notebooks: 'Notebooks',
  audit: 'Sealed audit & infrastructure',
};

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
  const [showAllTabs, setShowAllTabs] = useState(false);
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
  const [recursionStatus, setRecursionStatus] = useState<RecursionStatusResponse | null>(() =>
    reishiApi.peekCache<RecursionStatusResponse>('/api/recursion/status?cycle_limit=5'),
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

  useEffect(() => {
    if (window.scrollY > 0) window.scrollTo(0, 0);
  }, [activeTab]);

  useEffect(() => {
    if (showAllTabs) return;
    const tab = document.getElementById(`tab-${activeTab}`);
    if (tab && tab.parentElement && tab.parentElement.scrollWidth > tab.parentElement.clientWidth) {
      tab.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }
  }, [activeTab, showAllTabs]);

  const fetchIntegritySummary = useCallback(async () => {
    const res = await reishiApi.getIntegrityReport().catch(() => null);
    setIntegritySummary(res);
  }, []);

  const fetchRecursionSummary = useCallback(async (fresh = false) => {
    const res = await reishiApi.getRecursionStatus({ cycleLimit: 5, fresh }).catch(() => null);
    setRecursionStatus(res);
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
    void fetchRecursionSummary();
  }, [fetchHealth, fetchIntegritySummary, fetchRecursionSummary]);

  const handleGlobalRefresh = useCallback(() => {
    reishiApi.clearCache();
    void reishiApi.forceRefreshTelemetry().catch(() => null);
    void fetchHealth();
    void fetchIntegritySummary();
    void fetchRecursionSummary(true);
    setRefreshToken((prev) => prev + 1);
  }, [fetchHealth, fetchIntegritySummary, fetchRecursionSummary]);

  const handleApprovalDecisionComplete = useCallback(() => {
    void fetchHealth({ fresh: true });
    void fetchIntegritySummary();
    void fetchRecursionSummary(true);
    setRefreshToken((prev) => prev + 1);
  }, [fetchHealth, fetchIntegritySummary, fetchRecursionSummary]);

  return (
    <div className="min-h-screen text-slate-100">
      <TopStatusBar
        health={health}
        connected={connected}
        loading={healthLoading}
        onRefresh={handleGlobalRefresh}
        onOpenAutoIngest={() => setAutoIngestOpen(true)}
        onOpenDatasetExport={() => setDatasetExportOpen(true)}
        integritySummary={integritySummary}
        onOpenIntegrity={() => {
          setShowAllTabs(false);
          setActiveTab('integrity');
        }}
        onOpenApprovals={() => setApprovalsOpen(true)}
        recursionSummary={
          recursionStatus
            ? {
                harnessVersion: recursionStatus.active_harness.version_id,
                schedulerRunning: recursionStatus.scheduler.running,
                cyclesCompleted: recursionStatus.scheduler.cycles_completed,
              }
            : null
        }
        onOpenRecursion={() => {
          setShowAllTabs(false);
          setActiveTab('harness');
        }}
      />

      <nav
        aria-label="Primary views"
        className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#101219]"
      >
        <div
          id="dashboard-tabs"
          role="tablist"
          aria-label="Dashboard"
          className={`page-width dashboard-tabs ${showAllTabs ? 'show-all-tabs' : ''}`}
          onKeyDown={(event) => {
            const tabs = event.currentTarget.querySelectorAll<HTMLButtonElement>('[role=tab]');
            const current = NAV_ITEMS.findIndex((item) => item.id === activeTab);
            let next: number;
            switch (event.key) {
              case 'ArrowRight':
                next = (current + 1) % tabs.length;
                break;
              case 'ArrowLeft':
                next = (current + tabs.length - 1) % tabs.length;
                break;
              case 'Home':
                next = 0;
                break;
              case 'End':
                next = tabs.length - 1;
                break;
              default:
                return;
            }
            event.preventDefault();
            tabs[next].focus();
            setActiveTab(NAV_ITEMS[next].id);
          }}
        >
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              id={`tab-${item.id}`}
              type="button"
              role="tab"
              aria-selected={activeTab === item.id}
              aria-controls="dashboard-view"
              tabIndex={activeTab === item.id ? 0 : -1}
              onClick={() => {
                setActiveTab(item.id);
                setShowAllTabs(false);
              }}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="icon-btn tabs-toggle"
          aria-label="Show all views"
          aria-controls="dashboard-tabs"
          aria-expanded={showAllTabs}
          onClick={() => setShowAllTabs(!showAllTabs)}
        >
          <ChevronDown size={17} className={showAllTabs ? 'rotate-180' : ''} />
        </button>
      </nav>

      <main className="page-width py-6 sm:py-7">
        {healthError && (
          <div className="mb-5">
            <ErrorBanner
              title="Backend Health Check Failed (/api/health)"
              message={healthError}
              onRetry={handleGlobalRefresh}
            />
          </div>
        )}

        <div id="dashboard-view" role="tabpanel" aria-labelledby={`tab-${activeTab}`} tabIndex={0}>
          {activeTab !== 'frontier' && (
            <h1 className="page-title mb-5">{VIEW_TITLES[activeTab]}</h1>
          )}
          {activeTab === 'frontier' && (
            <FrontierView refreshToken={refreshToken} onIngest={() => setAutoIngestOpen(true)} />
          )}
          {activeTab === 'monorepo' && <MonorepoView refreshToken={refreshToken} />}
          {activeTab === 'archive' && <ArchiveView refreshToken={refreshToken} />}
          {activeTab === 'literature' && <LiteratureView refreshToken={refreshToken} />}
          {activeTab === 'runs' && <RunsView refreshToken={refreshToken} />}
          {activeTab === 'incidents' && <IncidentsView refreshToken={refreshToken} />}
          {activeTab === 'integrity' && (
            <IntegrityView refreshToken={refreshToken} onReportUpdated={setIntegritySummary} />
          )}
          {activeTab === 'harness' && <HarnessView refreshToken={refreshToken} />}
          {activeTab === 'notebooks' && <NotebooksView refreshToken={refreshToken} />}
          {activeTab === 'audit' && <AuditInfraView refreshToken={refreshToken} />}
        </div>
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
      <DatasetExportModal open={datasetExportOpen} onClose={() => setDatasetExportOpen(false)} />
    </div>
  );
}
