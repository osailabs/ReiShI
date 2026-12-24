import { Fragment, useCallback, useEffect, useState } from 'react';
import { CheckCircle2, ChevronDown, ChevronRight, Plus, Search, ShieldAlert, X } from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  INCIDENT_CATEGORIES,
  INCIDENT_STATUSES,
  type IncidentItem,
  type IncidentsResponse,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, IncidentStatusBadge, SeverityBadge } from '../components/StatusBadges';

interface IncidentsViewProps {
  refreshToken: number;
}

function buildIncidentsCacheKey(params: {
  status?: string;
  category?: string;
  q?: string;
}): string {
  const sp = new URLSearchParams();
  if (params.status) sp.set('status', params.status);
  if (params.category) sp.set('category', params.category);
  if (params.q) sp.set('q', params.q);
  const qs = sp.toString();
  return qs ? `/api/incidents?${qs}` : '/api/incidents';
}

export function IncidentsView({ refreshToken }: IncidentsViewProps) {
  const [incidents, setIncidents] = useState<IncidentItem[]>(
    () => reishiApi.peekCache<IncidentsResponse>('/api/incidents')?.items ?? [],
  );
  const [loading, setLoading] = useState<boolean>(
    () => reishiApi.peekCache<IncidentsResponse>('/api/incidents') === null,
  );
  const [error, setError] = useState<string | null>(null);
  const [expandedIncidentIds, setExpandedIncidentIds] = useState<Set<string>>(() => new Set());

  const toggleExpandedIncident = (key: string) => {
    setExpandedIncidentIds((prev) => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  // Filters
  const [statusFilter, setStatusFilter] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  // Log incident form
  const [showCreate, setShowCreate] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newCategory, setNewCategory] = useState<string>('runtime_crash');
  const [newSymptoms, setNewSymptoms] = useState('');
  const [newComponents, setNewComponents] = useState('');
  const [creating, setCreating] = useState(false);

  // Resolve modal/panel
  const [resolvingTarget, setResolvingTarget] = useState<IncidentItem | null>(null);
  const [rootCause, setRootCause] = useState('');
  const [resolutionSummary, setResolutionSummary] = useState('');
  const [preventionGuard, setPreventionGuard] = useState('');
  const [resolving, setResolving] = useState(false);

  const fetchIncidents = useCallback(async () => {
    const cacheKey = buildIncidentsCacheKey({
      status: statusFilter || undefined,
      category: categoryFilter || undefined,
      q: searchQuery || undefined,
    });
    const cached = reishiApi.peekCache<IncidentsResponse>(cacheKey);
    if (cached) {
      setIncidents(cached.items);
    } else {
      setLoading(true);
    }
    setError(null);
    try {
      const res = await reishiApi.getIncidents({
        status: statusFilter || undefined,
        category: categoryFilter || undefined,
        q: searchQuery || undefined,
      });
      setIncidents(res.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [statusFilter, categoryFilter, searchQuery]);

  useEffect(() => {
    void fetchIncidents();
  }, [fetchIncidents, refreshToken]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newSymptoms.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const affected = newComponents
        .split(',')
        .map((c) => c.trim())
        .filter(Boolean);
      await reishiApi.createIncident({
        title: newTitle.trim(),
        category: newCategory,
        symptoms_summary: newSymptoms.trim(),
        affected_components: affected.length > 0 ? affected : undefined,
      });
      setNewTitle('');
      setNewSymptoms('');
      setNewComponents('');
      setShowCreate(false);
      await fetchIncidents();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleResolve = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!resolvingTarget || !rootCause.trim() || !resolutionSummary.trim()) return;
    setResolving(true);
    setError(null);
    try {
      const idOrCode = resolvingTarget.short_code || resolvingTarget.incident_id || '';
      await reishiApi.resolveIncident(idOrCode, {
        root_cause: rootCause.trim(),
        resolution_summary: resolutionSummary.trim(),
        prevention_guard: preventionGuard.trim() || undefined,
      });
      setResolvingTarget(null);
      setRootCause('');
      setResolutionSummary('');
      setPreventionGuard('');
      await fetchIncidents();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setResolving(false);
    }
  };

  const openIncidentsCount = incidents.filter(
    (inc) => inc.status === 'open' || inc.status === 'investigating' || inc.status === 'regressed',
  ).length;
  const resolvedIncidentsCount = incidents.filter(
    (inc) => inc.status === 'resolved' || inc.status === 'mitigated',
  ).length;
  const totalOccurrences = incidents.reduce((acc, inc) => acc + (inc.occurrence_count ?? 1), 0);

  return (
    <div className="space-y-5">
      {/* Live Incident Feedback Signal Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label">Incidents</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-white tabular-nums">
            {incidents.length}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-rose-400/90">Open or active</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-rose-300 tabular-nums">
            {openIncidentsCount}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-emerald-400/90">Resolved or mitigated</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-emerald-300 tabular-nums">
            {resolvedIncidentsCount}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-amber-400/90">Occurrences</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-amber-200 tabular-nums">
            {totalOccurrences}
          </div>
        </div>
      </div>

      {/* Header / Filters */}
      <div className="telemetry-panel flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex flex-wrap items-center gap-2">
          <form
            className="flex max-w-full items-center gap-1.5"
            onSubmit={(e) => {
              e.preventDefault();
              setSearchQuery(searchInput.trim());
            }}
          >
            <div className="relative min-w-0">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search INC-xxxx, symptoms…"
                aria-label="Search incidents"
                className="telemetry-input w-56 pl-8 text-xs"
              />
            </div>
            <button type="submit" className="telemetry-btn-secondary">
              Filter
            </button>
          </form>

          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            aria-label="Filter incidents by category"
            className="telemetry-input text-xs"
          >
            <option value="">All categories</option>
            {INCIDENT_CATEGORIES.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>

          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter incidents by status"
            className="telemetry-input text-xs"
          >
            <option value="">All statuses</option>
            {INCIDENT_STATUSES.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          {(categoryFilter || statusFilter || searchQuery) && (
            <button type="button" className="telemetry-btn-secondary" onClick={() => {
              setCategoryFilter(''); setStatusFilter(''); setSearchQuery(''); setSearchInput('');
            }}>Reset filters</button>
          )}
        </div>

        <button
          type="button"
          onClick={() => setShowCreate((v) => !v)}
          className="telemetry-btn-primary"
        >
          <Plus className="h-3.5 w-3.5" />
          Log Incident
        </button>
      </div>

      {/* Inline Log Incident Form */}
      {showCreate && (
        <form onSubmit={handleCreate} className="telemetry-panel space-y-3 p-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-100">Log Engineering Incident</h3>
            <button
              type="button"
              onClick={() => setShowCreate(false)}
              className="text-slate-400 hover:text-slate-200"
              aria-label="Close log incident form"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <label htmlFor="inc-title" className="mb-1.5 block text-xs font-medium text-slate-300">
                Title
              </label>
              <input
                id="inc-title"
                type="text"
                required
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder="e.g. Triton cache lock contention under multi-worker load"
                className="telemetry-input w-full text-xs"
              />
            </div>
            <div>
              <label htmlFor="inc-category" className="mb-1.5 block text-xs font-medium text-slate-300">
                Category
              </label>
              <select
                id="inc-category"
                value={newCategory}
                onChange={(e) => setNewCategory(e.target.value)}
                className="telemetry-input w-full font-mono text-xs"
              >
                {INCIDENT_CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {cat}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div>
            <label htmlFor="inc-symptoms" className="mb-1.5 block text-xs font-medium text-slate-300">
              Symptoms Summary
            </label>
            <textarea
              id="inc-symptoms"
              required
              rows={2}
              value={newSymptoms}
              onChange={(e) => setNewSymptoms(e.target.value)}
              placeholder="Observable metrics, stack trace hints, affected throughput..."
              className="telemetry-input w-full text-xs"
            />
          </div>
          <div>
            <label htmlFor="inc-components" className="mb-1.5 block text-xs font-medium text-slate-300">
              Affected Components (comma-separated, optional)
            </label>
            <input
              id="inc-components"
              type="text"
              value={newComponents}
              onChange={(e) => setNewComponents(e.target.value)}
              placeholder="e.g. packages/sdk, dataloader"
              className="telemetry-input w-full font-mono text-xs"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowCreate(false)}
              className="telemetry-btn-secondary"
            >
              Cancel
            </button>
            <button type="submit" disabled={creating} className="telemetry-btn-primary">
              {creating ? 'Logging…' : 'Create Incident'}
            </button>
          </div>
        </form>
      )}

      {/* Inline Resolve Incident Form */}
      {resolvingTarget && (
        <form
          onSubmit={handleResolve}
          className="telemetry-panel space-y-3 border-emerald-500/40 p-4"
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-emerald-300">
              Resolve {resolvingTarget.short_code}: {resolvingTarget.title}
            </h3>
            <button
              type="button"
              onClick={() => setResolvingTarget(null)}
              className="text-slate-400 hover:text-slate-200"
              aria-label="Close resolve incident form"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <div>
            <label htmlFor="res-root-cause" className="mb-1.5 block text-xs font-medium text-slate-300">
              Root Cause
            </label>
            <textarea
              id="res-root-cause"
              required
              rows={2}
              value={rootCause}
              onChange={(e) => setRootCause(e.target.value)}
              placeholder="Confirmed root cause mechanism..."
              className="telemetry-input w-full text-xs"
            />
          </div>
          <div>
            <label htmlFor="res-summary" className="mb-1.5 block text-xs font-medium text-slate-300">
              Resolution Summary
            </label>
            <textarea
              id="res-summary"
              required
              rows={2}
              value={resolutionSummary}
              onChange={(e) => setResolutionSummary(e.target.value)}
              placeholder="Exact fix applied and verified outcome..."
              className="telemetry-input w-full text-xs"
            />
          </div>
          <div>
            <label htmlFor="res-guard" className="mb-1.5 block text-xs font-medium text-slate-300">
              Prevention Guard (optional)
            </label>
            <input
              id="res-guard"
              type="text"
              value={preventionGuard}
              onChange={(e) => setPreventionGuard(e.target.value)}
              placeholder="Regression test, pre-flight check, or watchdog rule..."
              className="telemetry-input w-full text-xs"
            />
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setResolvingTarget(null)}
              className="telemetry-btn-secondary"
            >
              Cancel
            </button>
            <button type="submit" disabled={resolving} className="telemetry-btn-primary">
              <CheckCircle2 className="h-3.5 w-3.5" />
              {resolving ? 'Resolving…' : 'Confirm Resolution'}
            </button>
          </div>
        </form>
      )}

      {error && <ErrorBanner message={error} onRetry={fetchIncidents} />}

      {/* Table */}
      <div className="telemetry-panel overflow-hidden">
        <div className="flex items-center justify-between border-b border-white/[0.075] px-4 py-3.5">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-amber-400" />
            <h2 className="section-title">
              Incident history ({incidents.length})
            </h2>
          </div>
        </div>

        {loading && incidents.length === 0 ? (
          <div className="flex h-40 items-center justify-center font-mono text-xs text-slate-400">
            Loading incidents…
          </div>
        ) : incidents.length === 0 ? (
          <div className="p-4">
            <EmptyState
              icon={<ShieldAlert className="h-5 w-5" />}
              title={statusFilter || categoryFilter || searchQuery ? 'No matching incidents' : 'No Incidents Recorded'}
              description={statusFilter || categoryFilter || searchQuery
                ? 'Try clearing your filters or searching for a different symptom.'
                : 'Use Log Incident to record a runtime crash, performance issue or kernel bug.'}
            />
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="record-table w-full text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[#191d26] text-[12px] text-slate-400">
                <tr>
                  <th className="px-4 py-2.5">Code</th>
                  <th className="px-4 py-2.5">Title &amp; Symptoms</th>
                  <th className="px-4 py-2.5">Category</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Root Cause</th>
                  <th className="px-4 py-2.5">Resolution</th>
                  <th className="px-4 py-2.5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06] text-xs">
                {incidents.map((inc) => {
                  const rowKey = inc.incident_id ?? inc.short_code;
                  const isExpanded = expandedIncidentIds.has(rowKey);
                  return (
                    <Fragment key={rowKey}>
                      <tr
                        onClick={() => toggleExpandedIncident(rowKey)}
                        className={`cursor-pointer align-top transition hover:bg-white/[0.03] ${
                          isExpanded ? 'bg-white/[0.03]' : ''
                        }`}
                      >
                        <td className="px-4 py-3 font-mono font-semibold text-amber-300 whitespace-nowrap">
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              aria-label={
                                isExpanded
                                  ? `Collapse details for ${inc.short_code}`
                                  : `Expand details for ${inc.short_code}`
                              }
                              aria-expanded={isExpanded}
                              onClick={(e) => {
                                e.stopPropagation();
                                toggleExpandedIncident(rowKey);
                              }}
                              className="inline-flex h-6 w-6 items-center justify-center rounded text-slate-500 transition hover:bg-white/[0.08] hover:text-slate-200"
                            >
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <span>{inc.short_code}</span>
                          </div>
                        </td>
                        <td className="max-w-sm px-4 py-3">
                          <div className="line-clamp-1 font-medium text-slate-100" title={inc.title}>
                            {inc.title}
                          </div>
                          <div className="mt-0.5 line-clamp-2 text-[11px] leading-relaxed text-slate-400">
                            {inc.symptoms_summary}
                          </div>
                          {inc.affected_components && inc.affected_components.length > 0 && (
                            <div className="mt-1 flex flex-wrap gap-1">
                              {inc.affected_components.slice(0, 3).map((comp) => (
                                <Badge key={comp} tone="slate">
                                  {comp}
                                </Badge>
                              ))}
                              {inc.affected_components.length > 3 && (
                                <Badge tone="slate">+{inc.affected_components.length - 3}</Badge>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <div className="flex flex-col items-start gap-1">
                            <Badge tone="blue">{inc.category}</Badge>
                            {inc.severity && <SeverityBadge severity={inc.severity} />}
                          </div>
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <IncidentStatusBadge status={inc.status} />
                        </td>
                        <td className="record-detail max-w-[240px] px-4 py-3 text-slate-300">
                          <p className="line-clamp-2 leading-relaxed">{inc.root_cause ?? '—'}</p>
                        </td>
                        <td className="record-detail max-w-[260px] px-4 py-3 text-slate-300">
                          <p className="line-clamp-2 leading-relaxed">
                            {inc.resolution_summary ?? '—'}
                          </p>
                          {inc.prevention_guard && (
                            <div className="mt-1 line-clamp-1 font-mono text-[10px] text-emerald-400">
                              guard: {inc.prevention_guard}
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-3 text-right whitespace-nowrap">
                          {inc.status !== 'resolved' ? (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setResolvingTarget(inc);
                                setRootCause(inc.root_cause ?? '');
                                setResolutionSummary(inc.resolution_summary ?? '');
                                setPreventionGuard(inc.prevention_guard ?? '');
                              }}
                              className="telemetry-btn-secondary"
                            >
                              Resolve
                            </button>
                          ) : (
                            <span className="hidden text-slate-500 md:inline">—</span>
                          )}
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr data-testid={`inc-detail-${inc.short_code}`} className="bg-black/45">
                          <td colSpan={7} className="px-6 py-4">
                            <div className="grid gap-4 rounded-lg border border-white/[0.08] bg-[#070a10] p-4 lg:grid-cols-3">
                              <div className="min-w-0 space-y-1.5">
                                <div className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                  Symptoms
                                </div>
                                <div className="text-xs font-medium text-white">{inc.title}</div>
                                <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-slate-300">
                                  {inc.symptoms_summary}
                                </p>
                              </div>
                              <div className="min-w-0 space-y-1.5">
                                <div className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                  Root Cause
                                </div>
                                <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-slate-200">
                                  {inc.root_cause ?? 'Not yet diagnosed.'}
                                </p>
                              </div>
                              <div className="min-w-0 space-y-1.5">
                                <div className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                  Resolution &amp; Prevention Guard
                                </div>
                                <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-slate-200">
                                  {inc.resolution_summary ?? 'Unresolved.'}
                                </p>
                                {inc.prevention_guard && (
                                  <div className="rounded border border-emerald-500/20 bg-emerald-950/25 px-2.5 py-1.5 font-mono text-[11px] text-emerald-300">
                                    guard: {inc.prevention_guard}
                                  </div>
                                )}
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
