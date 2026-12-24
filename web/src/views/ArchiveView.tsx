import { Fragment, useCallback, useEffect, useState } from 'react';
import { Archive, ChevronDown, ChevronRight, Lightbulb, Plus, Search, Sparkles } from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  EXPERIMENT_AXES,
  IDEA_STATUSES,
  VERDICT_OPTIONS,
  type EntityIntegritySummary,
  type ExperimentItem,
  type ExperimentsResponse,
  type IdeaInboxResponse,
  type IdeaItem,
  type IntegrityReportResponse,
  type PriorArtCheckResponse,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, NoveltyBadge, VerdictBadge } from '../components/StatusBadges';
import { formatMultiplier } from '../utils/format';

interface ArchiveViewProps {
  refreshToken: number;
}

function InlineTrustBadge({
  summary,
  testId,
}: {
  summary: EntityIntegritySummary;
  testId: string;
}) {
  const tooltip =
    summary.findings.length > 0
      ? summary.findings.map((f) => `[${f.severity.toUpperCase()}] ${f.title}`).join('\n')
      : 'Verified — no active integrity findings';
  if (summary.trust_status === 'suspect' || summary.critical_count > 0) {
    const count = summary.critical_count > 0 ? summary.critical_count : summary.findings.length;
    return (
      <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
        <Badge tone="rose">{count} suspect</Badge>
      </span>
    );
  }
  if (summary.trust_status === 'flagged' || summary.warning_count > 0) {
    const count = summary.warning_count > 0 ? summary.warning_count : summary.findings.length;
    return (
      <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
        <Badge tone="amber">{count} warn</Badge>
      </span>
    );
  }
  return (
    <span title={tooltip} data-testid={testId} className="inline-flex shrink-0">
      <Badge tone="emerald">Verified</Badge>
    </span>
  );
}

const DEFAULT_EXPERIMENTS_CACHE_KEY = '/api/experiments?limit=50';

function buildExperimentsCacheKey(params: {
  axis?: string;
  verdict?: string;
  q?: string;
  limit: number;
}): string {
  const sp = new URLSearchParams();
  if (params.axis) sp.set('axis', params.axis);
  if (params.verdict) sp.set('verdict', params.verdict);
  if (params.q) sp.set('q', params.q);
  sp.set('limit', String(params.limit));
  return `/api/experiments?${sp.toString()}`;
}

export function ArchiveView({ refreshToken }: ArchiveViewProps) {
  // Experiments state
  const [experiments, setExperiments] = useState<ExperimentItem[]>(
    () => reishiApi.peekCache<ExperimentsResponse>(DEFAULT_EXPERIMENTS_CACHE_KEY)?.items ?? [],
  );
  const [totalExperiments, setTotalExperiments] = useState<number>(
    () => reishiApi.peekCache<ExperimentsResponse>(DEFAULT_EXPERIMENTS_CACHE_KEY)?.total ?? 0,
  );
  const [axisFilter, setAxisFilter] = useState('');
  const [verdictFilter, setVerdictFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [expLoading, setExpLoading] = useState<boolean>(
    () => reishiApi.peekCache<ExperimentsResponse>(DEFAULT_EXPERIMENTS_CACHE_KEY) === null,
  );
  const [expError, setExpError] = useState<string | null>(null);
  const [expandedExpIds, setExpandedExpIds] = useState<Set<string>>(() => new Set());
  const [experimentIntegrity, setExperimentIntegrity] = useState<
    Record<string, EntityIntegritySummary>
  >(
    () =>
      reishiApi.peekCache<IntegrityReportResponse>('/api/integrity/report')
        ?.experiment_summaries ?? {},
  );

  const toggleExpandedExp = (experimentId: string) => {
    setExpandedExpIds((prev) => {
      const next = new Set(prev);
      if (next.has(experimentId)) {
        next.delete(experimentId);
      } else {
        next.add(experimentId);
      }
      return next;
    });
  };

  // Prior-Art Check state
  const [paTitle, setPaTitle] = useState('');
  const [paHypothesis, setPaHypothesis] = useState('');
  const [paAxis, setPaAxis] = useState('optimizer_schedule');
  const [paChecking, setPaChecking] = useState(false);
  const [paResult, setPaResult] = useState<PriorArtCheckResponse | null>(null);
  const [paError, setPaError] = useState<string | null>(null);

  // Idea Inbox state
  const [ideas, setIdeas] = useState<IdeaItem[]>(
    () => reishiApi.peekCache<IdeaInboxResponse>('/api/idea-inbox')?.items ?? [],
  );
  const [ideaStatusFilter, setIdeaStatusFilter] = useState('');
  const [ideaLoading, setIdeaLoading] = useState<boolean>(
    () => reishiApi.peekCache<IdeaInboxResponse>('/api/idea-inbox') === null,
  );
  const [ideaError, setIdeaError] = useState<string | null>(null);
  const [newIdeaTitle, setNewIdeaTitle] = useState('');
  const [newIdeaDesc, setNewIdeaDesc] = useState('');
  const [newIdeaAxis, setNewIdeaAxis] = useState('');
  const [newIdeaPriority, setNewIdeaPriority] = useState(50);
  const [ideaSubmitting, setIdeaSubmitting] = useState(false);

  const fetchExperiments = useCallback(async () => {
    const cacheKey = buildExperimentsCacheKey({
      axis: axisFilter || undefined,
      verdict: verdictFilter || undefined,
      q: searchQuery || undefined,
      limit: 50,
    });
    const cached = reishiApi.peekCache<ExperimentsResponse>(cacheKey);
    if (cached) {
      setExperiments(cached.items);
      setTotalExperiments(cached.total);
    } else {
      setExpLoading(true);
    }
    setExpError(null);
    try {
      const res = await reishiApi.getExperiments({
        axis: axisFilter || undefined,
        verdict: verdictFilter || undefined,
        q: searchQuery || undefined,
        limit: 50,
      });
      setExperiments(res.items);
      setTotalExperiments(res.total);
    } catch (err) {
      setExpError(err instanceof Error ? err.message : String(err));
    } finally {
      setExpLoading(false);
    }
  }, [axisFilter, verdictFilter, searchQuery]);

  const fetchIdeas = useCallback(async () => {
    const cacheKey = ideaStatusFilter
      ? `/api/idea-inbox?status=${encodeURIComponent(ideaStatusFilter)}`
      : '/api/idea-inbox';
    const cached = reishiApi.peekCache<IdeaInboxResponse>(cacheKey);
    if (cached) {
      setIdeas(cached.items);
    } else {
      setIdeaLoading(true);
    }
    setIdeaError(null);
    try {
      const res = await reishiApi.getIdeaInbox(ideaStatusFilter || undefined);
      setIdeas(res.items);
    } catch (err) {
      setIdeaError(err instanceof Error ? err.message : String(err));
    } finally {
      setIdeaLoading(false);
    }
  }, [ideaStatusFilter]);

  useEffect(() => {
    void fetchExperiments();
  }, [fetchExperiments, refreshToken]);

  useEffect(() => {
    void fetchIdeas();
  }, [fetchIdeas, refreshToken]);

  useEffect(() => {
    let active = true;
    void reishiApi
      .getIntegrityReport()
      .then((res) => {
        if (active) {
          setExperimentIntegrity(res.experiment_summaries ?? {});
        }
      })
      .catch(() => null);
    return () => {
      active = false;
    };
  }, [refreshToken]);

  const handlePriorArtCheck = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!paTitle.trim()) return;
    setPaChecking(true);
    setPaError(null);
    try {
      const res = await reishiApi.checkPriorArt({
        title: paTitle.trim(),
        hypothesis: paHypothesis.trim() || paTitle.trim(),
        axis: paAxis || undefined,
      });
      setPaResult(res);
    } catch (err) {
      setPaError(err instanceof Error ? err.message : String(err));
    } finally {
      setPaChecking(false);
    }
  };

  const handleSubmitIdea = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newIdeaTitle.trim() || !newIdeaDesc.trim()) return;
    setIdeaSubmitting(true);
    setIdeaError(null);
    try {
      await reishiApi.createIdea({
        title: newIdeaTitle.trim(),
        description: newIdeaDesc.trim(),
        axis: newIdeaAxis || undefined,
        source: 'human',
        priority: Number(newIdeaPriority) || 50,
      });
      setNewIdeaTitle('');
      setNewIdeaDesc('');
      await fetchIdeas();
    } catch (err) {
      setIdeaError(err instanceof Error ? err.message : String(err));
    } finally {
      setIdeaSubmitting(false);
    }
  };

  const handleUpdateIdeaStatus = async (ideaId: string, status: string) => {
    setIdeaError(null);
    try {
      const updated = await reishiApi.updateIdeaStatus(ideaId, status);
      setIdeas((prev) => prev.map((item) => (item.idea_id === ideaId ? updated : item)));
    } catch (err) {
      setIdeaError(err instanceof Error ? err.message : String(err));
    }
  };

  const confirmedCount = experiments.filter((e) => e.verdict === 'confirmed').length;
  const negativeCount = experiments.filter(
    (e) => e.verdict === 'refuted' || e.verdict === 'invalid',
  ).length;
  const pendingCount = experiments.filter(
    (e) => e.verdict === 'pending' || e.verdict === 'running',
  ).length;

  return (
    <div className="space-y-5">
      {/* Compact Live Archive Signal Strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label">Experiments</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-white tabular-nums">
            {totalExperiments}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-emerald-400/90">Confirmed</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-emerald-300 tabular-nums">
            {confirmedCount}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-rose-400/90">Refuted or invalid</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-rose-300 tabular-nums">
            {negativeCount}
          </div>
        </div>
        <div className="telemetry-kpi-card px-4 py-3">
          <div className="metric-label text-[#93b4ff]">Pending or running</div>
          <div className="mt-1 text-2xl font-semibold tracking-tight text-slate-100 tabular-nums">
            {pendingCount}
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-end gap-2">
        {experiments.length < totalExperiments && (
          <span className="mr-auto text-xs text-slate-400">Verdict counts cover the {experiments.length} shown.</span>
        )}
        <a href="#prior-art" className="telemetry-btn-secondary"><Sparkles size={15} />Prior-art check</a>
        <a href="#ideas" className="telemetry-btn-secondary"><Lightbulb size={15} />Idea inbox ({ideas.length})</a>
      </div>

      {/* Experiments Archive */}
      <div className="telemetry-panel overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.075] px-4 py-3.5">
          <div className="flex items-center gap-2">
            <Archive className="h-4 w-4 text-[#93b4ff]" />
            <h2 className="section-title">
              Experiment Archive ({totalExperiments})
            </h2>
          </div>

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
                  placeholder="Search experiments…"
                  aria-label="Search experiments"
                  className="telemetry-input w-48 pl-8 text-xs"
                />
              </div>
              <button type="submit" className="telemetry-btn-secondary">
                Filter
              </button>
            </form>

            <select
              value={axisFilter}
              onChange={(e) => setAxisFilter(e.target.value)}
              aria-label="Filter by axis"
              className="telemetry-input text-xs"
            >
              <option value="">All axes</option>
              {EXPERIMENT_AXES.map((axis) => (
                <option key={axis} value={axis}>
                  {axis}
                </option>
              ))}
            </select>

            <select
              value={verdictFilter}
              onChange={(e) => setVerdictFilter(e.target.value)}
              aria-label="Filter by verdict"
              className="telemetry-input text-xs"
            >
              <option value="">All verdicts</option>
              {VERDICT_OPTIONS.map((v) => (
                <option key={v} value={v}>
                  {v}
                </option>
              ))}
            </select>
            {(axisFilter || verdictFilter || searchQuery) && (
              <button type="button" className="telemetry-btn-secondary" onClick={() => {
                setAxisFilter(''); setVerdictFilter(''); setSearchQuery(''); setSearchInput('');
              }}>Reset filters</button>
            )}
          </div>
        </div>

        {expError && (
          <div className="p-4">
            <ErrorBanner message={expError} onRetry={fetchExperiments} />
          </div>
        )}

        {expLoading && experiments.length === 0 ? (
          <div className="flex h-40 items-center justify-center font-mono text-xs text-slate-400">
            Loading experiments…
          </div>
        ) : experiments.length === 0 ? (
          <div className="p-4">
            <EmptyState
              icon={<Archive className="h-5 w-5" />}
              title={axisFilter || verdictFilter || searchQuery ? 'No matching experiments' : 'No Experiments Archived Yet'}
              description="No experiments match the current filter criteria. Record your first experiment via the MCP server, SDK, or CLI."
              commandHint="reishi experiments list"
            />
          </div>
        ) : (
          <div className="max-h-[65vh] overflow-auto">
            <table className="record-table w-full text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[#191d26] text-[12px] text-slate-400">
                <tr>
                  <th className="min-w-[140px] px-4 py-2.5">Code</th>
                  <th className="min-w-[300px] px-4 py-2.5">Title</th>
                  <th className="w-[130px] px-4 py-2.5">Axis</th>
                  <th className="w-[108px] px-4 py-2.5">Verdict</th>
                  <th className="w-[100px] px-4 py-2.5">Novelty</th>
                  <th className="w-[88px] px-4 py-2.5 text-right">M_FLOP</th>
                  <th className="w-[104px] px-4 py-2.5 text-right">M_wallclock</th>
                  <th className="w-[270px] min-w-[200px] max-w-[340px] px-4 py-2.5">Diagnosis</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06] text-xs">
                {experiments.map((exp) => {
                  const isExpanded = expandedExpIds.has(exp.experiment_id);
                  const hasLongDetail =
                    (exp.diagnosis?.length ?? 0) > 95 || (exp.hypothesis?.length ?? 0) > 110;
                  return (
                    <Fragment key={exp.experiment_id}>
                      <tr
                        onClick={() => toggleExpandedExp(exp.experiment_id)}
                        className={`cursor-pointer align-top transition hover:bg-white/[0.03] ${
                          isExpanded ? 'bg-white/[0.03]' : ''
                        }`}
                      >
                        <td className="px-4 py-3 font-mono font-semibold text-[#b4ccff] whitespace-nowrap">
                          <div className="flex items-center gap-1.5">
                            <button
                              type="button"
                              aria-label={
                                isExpanded
                                  ? `Collapse details for ${exp.short_code}`
                                  : `Expand details for ${exp.short_code}`
                              }
                              aria-expanded={isExpanded}
                              onClick={(e) => {
                                e.stopPropagation();
                                toggleExpandedExp(exp.experiment_id);
                              }}
                              className="inline-flex h-6 w-6 items-center justify-center rounded text-slate-500 transition hover:bg-white/[0.08] hover:text-slate-200"
                            >
                              {isExpanded ? (
                                <ChevronDown className="h-3.5 w-3.5" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <span>{exp.short_code}</span>
                            {experimentIntegrity[exp.experiment_id] && (
                              <InlineTrustBadge
                                summary={experimentIntegrity[exp.experiment_id]}
                                testId={`exp-trust-badge-${exp.short_code}`}
                              />
                            )}
                          </div>
                        </td>
                        <td className="max-w-md px-4 py-3">
                          <div className="line-clamp-2 font-medium text-slate-100" title={exp.title}>
                            {exp.title}
                          </div>
                          <div
                            className="mt-0.5 line-clamp-1 text-[12px] text-slate-400"
                            title={exp.hypothesis}
                          >
                            {exp.hypothesis}
                          </div>
                        </td>
                        <td className="px-4 py-3 font-mono text-slate-300 whitespace-nowrap">
                          {exp.axis}
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <VerdictBadge verdict={exp.verdict} />
                        </td>
                        <td className="px-4 py-3 whitespace-nowrap">
                          <NoveltyBadge novelty={exp.novelty_status} />
                        </td>
                        <td data-label="FLOP multiplier" className="px-4 py-3 text-right font-mono text-emerald-300 tabular-nums whitespace-nowrap">
                          {formatMultiplier(exp.best_m_flop)}
                        </td>
                        <td data-label="Wallclock multiplier" className="px-4 py-3 text-right font-mono text-[#b4ccff] tabular-nums whitespace-nowrap">
                          {formatMultiplier(exp.best_m_wallclock)}
                        </td>
                        <td className="record-detail max-w-[320px] px-4 py-3 text-slate-400">
                          {exp.diagnosis ? (
                            <div>
                              <p className="line-clamp-2 leading-relaxed text-slate-300/90">
                                {exp.diagnosis}
                              </p>
                              {hasLongDetail && (
                                <span className="mt-1 inline-block font-mono text-[10px] text-[#93b4ff]">
                                  {isExpanded ? 'Hide full details' : 'Read full diagnosis'}
                                </span>
                              )}
                            </div>
                          ) : (
                            '—'
                          )}
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr
                          data-testid={`exp-detail-${exp.short_code}`}
                          className="bg-black/45"
                        >
                          <td colSpan={8} className="px-6 py-4">
                            <div className="grid gap-4 rounded-lg border border-white/[0.08] bg-[#070a10] p-4 lg:grid-cols-2">
                              <div className="min-w-0 space-y-2">
                                <div className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                  Full Title &amp; Hypothesis
                                </div>
                                <div className="text-xs font-medium text-white">
                                  {exp.title}
                                </div>
                                <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-slate-300">
                                  {exp.hypothesis}
                                </p>
                              </div>
                              <div className="min-w-0 space-y-2">
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                    Full Diagnosis
                                  </span>
                                  <span className="font-mono text-[10px] text-slate-500">
                                    {exp.experiment_id.slice(0, 8)} ·{' '}
                                    {new Date(exp.created_at).toLocaleString()}
                                  </span>
                                </div>
                                <p className="whitespace-pre-wrap text-[12px] leading-relaxed text-slate-200">
                                  {exp.diagnosis ?? 'No diagnosis recorded yet.'}
                                </p>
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

      {/* Prior-Art Check + Optional Async Idea Inbox */}
      <div className="grid gap-5 lg:grid-cols-2">
        {/* Prior-Art Check */}
        <div id="prior-art" className="telemetry-panel scroll-mt-16 p-4">
          <div className="mb-3 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-violet-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Prior-Art Check</h3>
              <p className="text-[11px] text-slate-400">
                Verify novelty against archived experiments before launching compute.
              </p>
            </div>
          </div>

          <form onSubmit={handlePriorArtCheck} className="space-y-3">
            <div>
              <label htmlFor="pa-title" className="mb-1.5 block text-xs font-medium text-slate-300">
                Proposed Experiment Title
              </label>
              <input
                id="pa-title"
                type="text"
                required
                value={paTitle}
                onChange={(e) => setPaTitle(e.target.value)}
                placeholder="e.g. Muon orthogonalization on QKV projections"
                className="telemetry-input w-full text-xs"
              />
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div>
                <label htmlFor="pa-axis" className="mb-1.5 block text-xs font-medium text-slate-300">
                  Axis
                </label>
                <select
                  id="pa-axis"
                  value={paAxis}
                  onChange={(e) => setPaAxis(e.target.value)}
                  className="telemetry-input w-full font-mono text-xs"
                >
                  {EXPERIMENT_AXES.map((axis) => (
                    <option key={axis} value={axis}>
                      {axis}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end">
                <button
                  type="submit"
                  disabled={paChecking || !paTitle.trim()}
                  className="telemetry-btn-primary w-full"
                >
                  {paChecking ? 'Checking…' : 'Check Prior Art'}
                </button>
              </div>
            </div>

            <div>
              <label htmlFor="pa-hypothesis" className="mb-1.5 block text-xs font-medium text-slate-300">
                Hypothesis / Summary (optional)
              </label>
              <textarea
                id="pa-hypothesis"
                rows={2}
                value={paHypothesis}
                onChange={(e) => setPaHypothesis(e.target.value)}
                placeholder="Expected mechanism and delta vs. current frontier..."
                className="telemetry-input w-full text-xs"
              />
            </div>
          </form>

          {paError && (
            <div className="mt-3">
              <ErrorBanner title="Prior-Art Check Failed" message={paError} />
            </div>
          )}

          {paResult && (
            <div
              data-testid="prior-art-result"
              className="mt-4 space-y-2.5 rounded-lg border border-slate-800 bg-obsidian-950 p-3.5 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[10px] uppercase text-slate-400">
                    Classification
                  </span>
                  <Badge
                    tone={
                      paResult.classification === 'novel'
                        ? 'emerald'
                        : paResult.classification === 'already_done'
                          ? 'rose'
                          : 'amber'
                    }
                  >
                    {paResult.classification}
                  </Badge>
                </div>
                <NoveltyBadge novelty={paResult.recommended_novelty_status} />
              </div>

              <div className="text-[11px] text-slate-300">
                <span className="font-mono text-slate-500">Action: </span>
                {paResult.suggested_action}
              </div>

              {paResult.exact_or_near_duplicate && (
                <div className="rounded border border-rose-500/30 bg-rose-950/20 p-2 font-mono text-[11px] text-rose-200">
                  Duplicate match:{' '}
                  {paResult.exact_or_near_duplicate.short_code ??
                    paResult.exact_or_near_duplicate.title ??
                    JSON.stringify(paResult.exact_or_near_duplicate)}
                </div>
              )}

              <div>
                <div className="mb-1.5 font-mono text-[10px] uppercase text-slate-500">
                  Closest Precedents ({paResult.closest_precedents.length})
                </div>
                {paResult.closest_precedents.length === 0 ? (
                  <p className="text-[11px] text-slate-500">No close precedents in archive.</p>
                ) : (
                  <ul className="space-y-1.5">
                    {paResult.closest_precedents.map((prec, idx) => (
                      <li
                        key={prec.experiment_id ?? prec.short_code ?? idx}
                        className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800/80 bg-obsidian-900 px-2.5 py-1.5 text-[11px]"
                      >
                        <div className="min-w-0">
                          <span className="font-mono text-cyan-300">
                            {prec.short_code ?? `#${idx + 1}`}
                          </span>{' '}
                          <span className="text-slate-200">{prec.title ?? 'Untitled'}</span>
                        </div>
                        <div className="flex items-center gap-2 font-mono text-[10px] text-slate-400">
                          {prec.verdict && <VerdictBadge verdict={prec.verdict} />}
                          {typeof prec.similarity === 'number' && (
                            <span>sim {(prec.similarity * 100).toFixed(0)}%</span>
                          )}
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Optional Async Idea Inbox */}
        <div id="ideas" className="telemetry-panel flex scroll-mt-16 flex-col p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Lightbulb className="h-4 w-4 text-amber-400" />
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Idea Inbox ({ideas.length})
                </h3>
                <p className="text-[11px] text-slate-400">
                  Queue a hypothesis for review against earlier experiments.
                </p>
              </div>
            </div>
            <select
              value={ideaStatusFilter}
              onChange={(e) => setIdeaStatusFilter(e.target.value)}
              aria-label="Filter ideas by status"
              className="telemetry-input font-mono text-[11px]"
            >
              <option value="">All statuses</option>
              {IDEA_STATUSES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          <form
            onSubmit={handleSubmitIdea}
            className="mb-4 space-y-2.5 rounded-lg border border-slate-800 bg-obsidian-950/80 p-3"
          >
            <input
              type="text"
              required
              value={newIdeaTitle}
              onChange={(e) => setNewIdeaTitle(e.target.value)}
              placeholder="Drop in a research idea title..."
              aria-label="Idea title"
              className="telemetry-input w-full text-xs"
            />
            <textarea
              required
              rows={2}
              value={newIdeaDesc}
              onChange={(e) => setNewIdeaDesc(e.target.value)}
              placeholder="Describe the hypothesis, mechanism, or proposed test..."
              aria-label="Idea description"
              className="telemetry-input w-full text-xs"
            />
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={newIdeaAxis}
                onChange={(e) => setNewIdeaAxis(e.target.value)}
                aria-label="Idea axis"
                className="telemetry-input font-mono text-[11px]"
              >
                <option value="">Axis (optional)</option>
                {EXPERIMENT_AXES.map((axis) => (
                  <option key={axis} value={axis}>
                    {axis}
                  </option>
                ))}
              </select>
              <input
                type="number"
                min={1}
                max={100}
                value={newIdeaPriority}
                onChange={(e) => setNewIdeaPriority(Number(e.target.value))}
                aria-label="Idea priority"
                className="telemetry-input w-20 font-mono text-[11px]"
                title="Priority (1-100)"
              />
              <button
                type="submit"
                disabled={ideaSubmitting || !newIdeaTitle.trim() || !newIdeaDesc.trim()}
                className="telemetry-btn-primary ml-auto"
              >
                <Plus className="h-3.5 w-3.5" />
                {ideaSubmitting ? 'Submitting…' : 'Queue Idea'}
              </button>
            </div>
          </form>

          {ideaError && (
            <div className="mb-3">
              <ErrorBanner title="Idea Inbox Error" message={ideaError} onRetry={fetchIdeas} />
            </div>
          )}

          {ideaLoading && ideas.length === 0 ? (
            <div className="flex h-32 items-center justify-center font-mono text-xs text-slate-400">
              Loading ideas…
            </div>
          ) : ideas.length === 0 ? (
            <EmptyState
              icon={<Lightbulb className="h-5 w-5" />}
              title="Idea Inbox Is Empty"
              description="Submit an optional hypothesis above for autonomous prior-art vetting and scheduling."
            />
          ) : (
            <div className="max-h-72 space-y-2 overflow-y-auto pr-1">
              {ideas.map((idea) => (
                <div
                  key={idea.idea_id}
                  className="rounded-lg border border-slate-800/80 bg-obsidian-950/60 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="font-semibold text-slate-100">{idea.title}</div>
                      <p className="mt-1 text-[11px] text-slate-400">{idea.description}</p>
                    </div>
                    <select
                      value={idea.status}
                      onChange={(e) => handleUpdateIdeaStatus(idea.idea_id, e.target.value)}
                      aria-label={`Status for ${idea.title}`}
                      className="rounded border border-slate-700 bg-obsidian-900 px-2 py-1 font-mono text-[10px] text-slate-200"
                    >
                      {IDEA_STATUSES.map((s) => (
                        <option key={s} value={s}>
                          {s}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-500">
                    {idea.axis && <Badge tone="cyan">{idea.axis}</Badge>}
                    <span>src: {idea.source}</span>
                    <span>prio: {idea.priority}</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
