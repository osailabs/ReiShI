import { Fragment, useCallback, useEffect, useMemo, useState } from 'react';
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  EyeOff,
  Layers,
  Plus,
  RefreshCw,
  ScanSearch,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  Users,
  XCircle,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  CUSTOM_RULE_OPERATORS,
  EXPERIMENT_AXES,
  INTEGRITY_CATEGORIES,
  VERDICT_OPTIONS,
  type CustomRuleOperator,
  type CustomRuleTarget,
  type IntegrityFeedbackVerdict,
  type IntegrityFindingItem,
  type IntegrityLayer,
  type IntegrityReportResponse,
  type IntegritySeverity,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, SeverityBadge } from '../components/StatusBadges';
import { formatTimestamp } from '../utils/format';

interface IntegrityViewProps {
  refreshToken: number;
  onReportUpdated?: (report: IntegrityReportResponse) => void;
}

function trustScoreToneClass(score: number): string {
  if (score >= 90) return 'text-emerald-300';
  if (score >= 70) return 'text-amber-300';
  return 'text-rose-300';
}

function layerBadgeTone(layer: IntegrityLayer): 'cyan' | 'violet' | 'emerald' {
  if (layer === 'static') return 'cyan';
  if (layer === 'dynamic') return 'violet';
  return 'emerald';
}

function formatPrecisionPct(precision: number): string {
  return `${Math.round(precision * 100)}%`;
}

function formatExpMultiplier(logVal: number): string {
  const expVal = Math.exp(logVal);
  if (!Number.isFinite(expVal)) return '—';
  return `${expVal.toFixed(2)}x`;
}

function parseRuleThreshold(
  raw: string,
  operator: CustomRuleOperator,
): number | string | boolean {
  const trimmed = raw.trim();
  if (operator === 'contains' || operator === 'not_contains') {
    return trimmed;
  }
  if (trimmed.toLowerCase() === 'true') return true;
  if (trimmed.toLowerCase() === 'false') return false;
  if (trimmed !== '') {
    const asNum = Number(trimmed);
    if (Number.isFinite(asNum)) {
      return asNum;
    }
  }
  return trimmed;
}

const DEFAULT_INTEGRITY_REPORT_KEY =
  '/api/integrity/report?include_info=false&include_dismissed=false&learn=false';

function buildIntegrityReportCacheKey(includeInfo: boolean, includeDismissed: boolean): string {
  const sp = new URLSearchParams({
    include_info: String(includeInfo),
    include_dismissed: String(includeDismissed),
    learn: 'false',
  });
  return `/api/integrity/report?${sp.toString()}`;
}

export function IntegrityView({ refreshToken, onReportUpdated }: IntegrityViewProps) {
  const [report, setReport] = useState<IntegrityReportResponse | null>(
    () =>
      reishiApi.peekCache<IntegrityReportResponse>(DEFAULT_INTEGRITY_REPORT_KEY) ??
      reishiApi.peekCache<IntegrityReportResponse>('/api/integrity/report'),
  );
  const [loading, setLoading] = useState<boolean>(
    () =>
      reishiApi.peekCache<IntegrityReportResponse>(DEFAULT_INTEGRITY_REPORT_KEY) === null &&
      reishiApi.peekCache<IntegrityReportResponse>('/api/integrity/report') === null,
  );
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [actionStatus, setActionStatus] = useState<string | null>(null);

  // Query toggles
  const [includeInfo, setIncludeInfo] = useState(false);
  const [includeDismissed, setIncludeDismissed] = useState(false);

  // Findings table filters
  const [severityFilter, setSeverityFilter] = useState<'all' | IntegritySeverity>('all');
  const [layerFilter, setLayerFilter] = useState<'all' | IntegrityLayer>('all');
  const [categoryFilter, setCategoryFilter] = useState('all');
  const [searchQuery, setSearchQuery] = useState('');

  // Expanded finding drawers & feedback state
  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());
  const [feedbackNotes, setFeedbackNotes] = useState<Record<string, string>>({});
  const [submittingFeedbackId, setSubmittingFeedbackId] = useState<string | null>(null);

  // Teach Custom Project Rule form state
  const [ruleId, setRuleId] = useState('');
  const [ruleTitle, setRuleTitle] = useState('');
  const [ruleTarget, setRuleTarget] = useState<CustomRuleTarget>('run');
  const [ruleFieldName, setRuleFieldName] = useState('');
  const [ruleOperator, setRuleOperator] = useState<CustomRuleOperator>('gte');
  const [ruleThreshold, setRuleThreshold] = useState('');
  const [ruleSeverity, setRuleSeverity] = useState<IntegritySeverity>('warning');
  const [ruleWhenAxis, setRuleWhenAxis] = useState('');
  const [ruleWhenTier, setRuleWhenTier] = useState('');
  const [ruleWhenVerdict, setRuleWhenVerdict] = useState('');
  const [ruleRationale, setRuleRationale] = useState('');
  const [ruleSubmitting, setRuleSubmitting] = useState(false);
  const [ruleError, setRuleError] = useState<string | null>(null);
  const [deletingRuleId, setDeletingRuleId] = useState<string | null>(null);

  const fetchReport = useCallback(async () => {
    const cacheKey = buildIntegrityReportCacheKey(includeInfo, includeDismissed);
    const cached = reishiApi.peekCache<IntegrityReportResponse>(cacheKey);
    if (cached) {
      setReport(cached);
    } else {
      setLoading(true);
    }
    setError(null);
    try {
      const res = await reishiApi.getIntegrityReport({
        include_info: includeInfo,
        include_dismissed: includeDismissed,
        learn: false,
      });
      setReport(res);
      onReportUpdated?.(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [includeInfo, includeDismissed, onReportUpdated]);

  useEffect(() => {
    void fetchReport();
  }, [fetchReport, refreshToken]);

  const handleRunScanAndLearn = async () => {
    setScanning(true);
    setError(null);
    setActionStatus(null);
    try {
      const res = await reishiApi.scanIntegrity({
        learn: true,
        include_info: includeInfo,
        include_dismissed: includeDismissed,
      });
      setReport(res);
      onReportUpdated?.(res);
      setActionStatus(
        `Scan complete: ${res.total_runs_audited} runs & ${res.total_experiments_audited} experiments audited (${res.learned_model.verified_runs_fitted} clean runs fitted).`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setScanning(false);
    }
  };

  const toggleExpanded = (findingId: string) => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(findingId)) {
        next.delete(findingId);
      } else {
        next.add(findingId);
      }
      return next;
    });
  };

  const handleFeedback = async (
    finding: IntegrityFindingItem,
    verdict: IntegrityFeedbackVerdict,
  ) => {
    setSubmittingFeedbackId(finding.finding_id);
    setError(null);
    setActionStatus(null);
    try {
      const note = feedbackNotes[finding.finding_id]?.trim() || undefined;
      await reishiApi.recordIntegrityFeedback({
        finding_id: finding.finding_id,
        rule_id: finding.rule_id,
        entity_type: finding.entity_type,
        entity_id: finding.entity_id,
        verdict,
        note,
        recorded_by: 'human',
      });
      setFeedbackNotes((prev) => {
        const next = { ...prev };
        delete next[finding.finding_id];
        return next;
      });
      const refreshed = await reishiApi.getIntegrityReport({
        include_info: includeInfo,
        include_dismissed: includeDismissed,
        learn: false,
      });
      setReport(refreshed);
      onReportUpdated?.(refreshed);
      const label =
        verdict === 'confirmed_catch'
          ? 'Confirmed Catch (TP)'
          : verdict === 'false_positive'
            ? 'False Positive (FP)'
            : 'Acknowledged';
      setActionStatus(`Recorded ${label} for ${finding.rule_id} (${finding.short_code ?? finding.entity_id}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmittingFeedbackId(null);
    }
  };

  const handleTeachRule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ruleId.trim() || !ruleTitle.trim() || !ruleFieldName.trim() || !ruleThreshold.trim()) {
      return;
    }
    setRuleSubmitting(true);
    setRuleError(null);
    setActionStatus(null);
    try {
      await reishiApi.teachIntegrityRule({
        rule_id: ruleId.trim(),
        title: ruleTitle.trim(),
        target: ruleTarget,
        field_name: ruleFieldName.trim(),
        operator: ruleOperator,
        threshold_value: parseRuleThreshold(ruleThreshold, ruleOperator),
        severity: ruleSeverity,
        when_axis: ruleWhenAxis || null,
        when_tier: ruleWhenTier.trim() || null,
        when_verdict: ruleWhenVerdict || null,
        rationale: ruleRationale.trim(),
        enabled: true,
        created_by: 'human',
      });
      const createdId = ruleId.trim();
      setRuleId('');
      setRuleTitle('');
      setRuleFieldName('');
      setRuleThreshold('');
      setRuleWhenAxis('');
      setRuleWhenTier('');
      setRuleWhenVerdict('');
      setRuleRationale('');
      const refreshed = await reishiApi.getIntegrityReport({
        include_info: includeInfo,
        include_dismissed: includeDismissed,
        learn: false,
      });
      setReport(refreshed);
      onReportUpdated?.(refreshed);
      setActionStatus(`Taught custom rule ${createdId} and re-audited archive.`);
    } catch (err) {
      setRuleError(err instanceof Error ? err.message : String(err));
    } finally {
      setRuleSubmitting(false);
    }
  };

  const handleDeleteRule = async (targetRuleId: string) => {
    setDeletingRuleId(targetRuleId);
    setRuleError(null);
    setActionStatus(null);
    try {
      await reishiApi.deleteIntegrityRule(targetRuleId);
      const refreshed = await reishiApi.getIntegrityReport({
        include_info: includeInfo,
        include_dismissed: includeDismissed,
        learn: false,
      });
      setReport(refreshed);
      onReportUpdated?.(refreshed);
      setActionStatus(`Deleted custom rule ${targetRuleId}.`);
    } catch (err) {
      setRuleError(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingRuleId(null);
    }
  };

  const availableCategories = useMemo(() => {
    const set = new Set<string>(INTEGRITY_CATEGORIES);
    if (report) {
      for (const f of report.findings) {
        if (f.category) set.add(f.category);
      }
      for (const cat of Object.keys(report.counts_by_category ?? {})) {
        set.add(cat);
      }
    }
    return Array.from(set);
  }, [report]);

  const filteredFindings = useMemo(() => {
    if (!report) return [];
    const q = searchQuery.trim().toLowerCase();
    return report.findings.filter((f) => {
      if (severityFilter !== 'all' && f.severity !== severityFilter) return false;
      if (layerFilter !== 'all' && f.layer !== layerFilter) return false;
      if (categoryFilter !== 'all' && f.category !== categoryFilter) return false;
      if (q) {
        const hay = [
          f.rule_id,
          f.title,
          f.summary,
          f.category,
          f.entity_id,
          f.short_code ?? '',
          f.claimed_value ?? '',
          f.observed_value ?? '',
        ]
          .join(' ')
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [report, severityFilter, layerFilter, categoryFilter, searchQuery]);

  const learned = report?.learned_model ?? null;
  const skuKeys = useMemo(() => {
    if (!learned) return [];
    const keys = new Set<string>([
      ...Object.keys(learned.mfu_by_sku ?? {}),
      ...Object.keys(learned.gpu_hr_per_e18_flops_by_sku ?? {}),
    ]);
    return Array.from(keys).sort();
  }, [learned]);

  const axisGainEntries = useMemo(
    () => Object.entries(learned?.log_m_flop_by_axis ?? {}).sort(([a], [b]) => a.localeCompare(b)),
    [learned],
  );

  const calibrationEntries = useMemo(
    () =>
      Object.values(learned?.rule_calibrations ?? {}).sort((a, b) =>
        a.rule_id.localeCompare(b.rule_id),
      ),
    [learned],
  );

  const staticCount = report?.counts_by_layer?.static ?? 0;
  const dynamicCount = report?.counts_by_layer?.dynamic ?? 0;
  const learnedCount = report?.counts_by_layer?.learned ?? 0;
  const activeFlagsTotal = (report?.critical_count ?? 0) + (report?.warning_count ?? 0);

  return (
    <div className="space-y-5">
      {/* Header + Action Bar */}
      <div className="telemetry-panel flex flex-wrap items-center justify-between gap-4 px-4 py-3.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <ScanSearch className="h-4 w-4 shrink-0 text-[#93b4ff]" />
            <h1 className="truncate text-sm font-semibold tracking-tight text-white">
              Integrity Linter &amp; Adaptive Learning Engine
            </h1>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Deterministic static physics, dynamic telemetry cross-checks, and online Bayesian rule
            calibration.
            {report && (
              <span className="ml-2 font-mono text-[10.5px] text-slate-500">
                Audited {report.total_experiments_audited} exp · {report.total_runs_audited} runs ·{' '}
                {formatTimestamp(report.generated_at)}
              </span>
            )}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-xs text-slate-300">
            <input
              type="checkbox"
              checked={includeInfo}
              onChange={(e) => setIncludeInfo(e.target.checked)}
              aria-label="Include Info"
              className="h-3.5 w-3.5 rounded border-white/20 bg-[#050608] accent-[#93b4ff]"
            />
            Include Info
          </label>

          <label className="inline-flex cursor-pointer items-center gap-1.5 font-mono text-xs text-slate-300">
            <input
              type="checkbox"
              checked={includeDismissed}
              onChange={(e) => setIncludeDismissed(e.target.checked)}
              aria-label="Show Dismissed"
              className="h-3.5 w-3.5 rounded border-white/20 bg-[#050608] accent-[#93b4ff]"
            />
            Show Dismissed
          </label>

          <button
            type="button"
            onClick={handleRunScanAndLearn}
            disabled={scanning}
            data-testid="run-scan-learn-btn"
            className="telemetry-btn-primary"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${scanning ? 'animate-spin' : ''}`} />
            {scanning ? 'Scanning…' : 'Run Scan & Learn'}
          </button>
        </div>
      </div>

      {error && (
        <ErrorBanner
          title="Integrity Audit Failed"
          message={error}
          onRetry={fetchReport}
        />
      )}

      {actionStatus && (
        <div
          role="status"
          className="flex items-center justify-between gap-2 rounded-xl border border-emerald-500/30 bg-emerald-950/20 px-4 py-2.5 text-xs text-emerald-200"
        >
          <div className="flex min-w-0 items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span className="truncate">{actionStatus}</span>
          </div>
          <button
            type="button"
            onClick={() => setActionStatus(null)}
            className="shrink-0 font-mono text-[10px] text-emerald-300/80 hover:text-emerald-200"
          >
            Dismiss
          </button>
        </div>
      )}

      {loading && !report ? (
        <div className="telemetry-panel flex h-48 items-center justify-center font-mono text-xs text-slate-400">
          Running deterministic integrity audit…
        </div>
      ) : report ? (
        <>
          {/* Top KPI Strip (4 crisp metric cards) */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {/* 1. Overall Trust Score */}
            <div className="telemetry-kpi-card px-4 py-3.5" data-testid="kpi-trust-score">
              <div className="prime-axis-kicker">OVERALL TRUST SCORE</div>
              <div
                className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${trustScoreToneClass(report.overall_trust_score)}`}
              >
                {report.overall_trust_score.toFixed(1)}%
              </div>
              <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[10.5px] text-slate-400 tabular-nums">
                <span className="text-emerald-300">{report.verified_count} verified</span>
                <span>·</span>
                <span className="text-amber-300">{report.flagged_count} flagged</span>
                <span>·</span>
                <span className="text-rose-300">{report.suspect_count} suspect</span>
              </div>
            </div>

            {/* 2. Active Flags */}
            <div className="telemetry-kpi-card px-4 py-3.5" data-testid="kpi-active-flags">
              <div className="prime-axis-kicker">ACTIVE FLAGS</div>
              <div
                className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${
                  report.critical_count > 0
                    ? 'text-rose-300'
                    : report.warning_count > 0
                      ? 'text-amber-300'
                      : 'text-emerald-300'
                }`}
              >
                {activeFlagsTotal}
              </div>
              <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[10.5px] text-slate-400 tabular-nums">
                <span className="text-rose-300">{report.critical_count} critical</span>
                <span>·</span>
                <span className="text-amber-300">{report.warning_count} warning</span>
                <span>·</span>
                <span className="text-slate-400">{report.dismissed_count} dismissed</span>
              </div>
            </div>

            {/* 3. Layer Coverage */}
            <div className="telemetry-kpi-card px-4 py-3.5" data-testid="kpi-layer-coverage">
              <div className="flex items-center justify-between">
                <span className="prime-axis-kicker">LAYER COVERAGE</span>
                <Layers className="h-3.5 w-3.5 text-slate-500" />
              </div>
              <div className="mt-2 grid grid-cols-3 gap-2 font-mono tabular-nums">
                <div className="rounded-md border border-[#93b4ff]/20 bg-[#93b4ff]/[0.06] px-2 py-1">
                  <div className="text-[9px] uppercase text-[#b4ccff]">Static</div>
                  <div className="text-sm font-semibold text-white">{staticCount}</div>
                </div>
                <div className="rounded-md border border-violet-400/20 bg-violet-500/[0.06] px-2 py-1">
                  <div className="text-[9px] uppercase text-violet-300">Dynamic</div>
                  <div className="text-sm font-semibold text-white">{dynamicCount}</div>
                </div>
                <div className="rounded-md border border-emerald-400/20 bg-emerald-500/[0.06] px-2 py-1">
                  <div className="text-[9px] uppercase text-emerald-300">Learned</div>
                  <div className="text-sm font-semibold text-white">{learnedCount}</div>
                </div>
              </div>
            </div>

            {/* 4. Adaptive Engine Memory */}
            <div className="telemetry-kpi-card px-4 py-3.5" data-testid="kpi-adaptive-memory">
              <div className="flex items-center justify-between">
                <span className="prime-axis-kicker text-emerald-400/90">
                  ADAPTIVE ENGINE MEMORY
                </span>
                <Brain className="h-3.5 w-3.5 text-emerald-400/80" />
              </div>
              <div className="mt-1.5 font-mono text-2xl font-semibold text-white tabular-nums">
                {learned?.verified_runs_fitted ?? 0}{' '}
                <span className="text-xs font-normal text-slate-400">runs fitted</span>
              </div>
              <div className="mt-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[10.5px] text-slate-400 tabular-nums">
                <span>{learned?.total_scans_learned ?? 0} scans</span>
                <span>·</span>
                <span>{learned?.custom_rules.length ?? 0} custom rules</span>
              </div>
            </div>
          </div>

          {/* Filterable Findings Table */}
          <div className="telemetry-panel overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.075] px-4 py-3.5">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 text-rose-400" />
                <h2 className="text-sm font-medium tracking-tight text-white">
                  Integrity Findings ({filteredFindings.length})
                </h2>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search rule, entity, claim…"
                    aria-label="Search findings"
                    className="telemetry-input w-52 pl-8 text-xs"
                  />
                </div>

                <select
                  value={severityFilter}
                  onChange={(e) =>
                    setSeverityFilter(e.target.value as 'all' | IntegritySeverity)
                  }
                  aria-label="Filter findings by severity"
                  className="telemetry-input font-mono text-xs"
                >
                  <option value="all">All severities</option>
                  <option value="critical">critical</option>
                  <option value="warning">warning</option>
                  <option value="info">info</option>
                </select>

                <select
                  value={layerFilter}
                  onChange={(e) => setLayerFilter(e.target.value as 'all' | IntegrityLayer)}
                  aria-label="Filter findings by layer"
                  className="telemetry-input font-mono text-xs"
                >
                  <option value="all">All layers</option>
                  <option value="static">static</option>
                  <option value="dynamic">dynamic</option>
                  <option value="learned">learned</option>
                </select>

                <select
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value)}
                  aria-label="Filter findings by category"
                  className="telemetry-input font-mono text-xs"
                >
                  <option value="all">All categories</option>
                  {availableCategories.map((cat) => (
                    <option key={cat} value={cat}>
                      {cat}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {report.findings.length === 0 ? (
              <div className="p-4">
                <EmptyState
                  icon={<ShieldCheck className="h-5 w-5 text-emerald-400" />}
                  title="Archive Integrity Verified"
                  description="Zero active static, dynamic, or learned integrity violations detected across audited runs and experiments."
                />
              </div>
            ) : filteredFindings.length === 0 ? (
              <div className="flex flex-col items-center justify-center gap-2 px-4 py-10 text-center">
                <p className="text-xs text-slate-400">
                  No findings match the current severity, layer, category, or search filters.
                </p>
                <button
                  type="button"
                  onClick={() => {
                    setSeverityFilter('all');
                    setLayerFilter('all');
                    setCategoryFilter('all');
                    setSearchQuery('');
                  }}
                  className="telemetry-btn-secondary"
                >
                  Reset Filters
                </button>
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-white/[0.075] bg-black/50 font-mono text-[10px] tracking-wider uppercase text-slate-400">
                    <tr>
                      <th className="w-[175px] px-4 py-2.5">Severity / Layer</th>
                      <th className="min-w-[240px] px-4 py-2.5">Rule &amp; Finding</th>
                      <th className="w-[150px] px-4 py-2.5">Entity</th>
                      <th className="w-[88px] px-4 py-2.5 text-right">Precision</th>
                      <th className="min-w-[260px] px-4 py-2.5">Claimed vs Observed</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] text-[11px]">
                    {filteredFindings.map((finding) => {
                      const isExpanded = expandedIds.has(finding.finding_id);
                      const isSubmittingThis = submittingFeedbackId === finding.finding_id;
                      const evidenceKeys = Object.keys(finding.evidence ?? {});
                      return (
                        <Fragment key={finding.finding_id}>
                          <tr
                            data-testid={`finding-row-${finding.finding_id}`}
                            onClick={() => toggleExpanded(finding.finding_id)}
                            className={`cursor-pointer align-top transition hover:bg-white/[0.03] ${
                              isExpanded ? 'bg-white/[0.035]' : ''
                            } ${finding.dismissed_as ? 'opacity-65' : ''}`}
                          >
                            <td className="px-4 py-3 whitespace-nowrap">
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  aria-label={
                                    isExpanded
                                      ? `Collapse finding ${finding.rule_id}`
                                      : `Expand finding ${finding.rule_id}`
                                  }
                                  aria-expanded={isExpanded}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    toggleExpanded(finding.finding_id);
                                  }}
                                  className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded text-slate-500 transition hover:bg-white/[0.08] hover:text-slate-200"
                                >
                                  {isExpanded ? (
                                    <ChevronDown className="h-3.5 w-3.5" />
                                  ) : (
                                    <ChevronRight className="h-3.5 w-3.5" />
                                  )}
                                </button>
                                <SeverityBadge severity={finding.severity} />
                                <Badge tone={layerBadgeTone(finding.layer)}>
                                  {finding.layer.toUpperCase()}
                                </Badge>
                              </div>
                            </td>

                            <td className="max-w-md px-4 py-3">
                              <div className="min-w-0">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="font-mono text-[11px] font-semibold text-[#b4ccff]">
                                    {finding.rule_id}
                                  </span>
                                  <Badge tone="slate">{finding.category}</Badge>
                                  {finding.dismissed_as && (
                                    <Badge tone="amber">
                                      <EyeOff className="h-2.5 w-2.5" />
                                      {finding.dismissed_as}
                                    </Badge>
                                  )}
                                </div>
                                <div
                                  className="mt-1 truncate font-medium text-slate-100"
                                  title={finding.title}
                                >
                                  {finding.title}
                                </div>
                              </div>
                            </td>

                            <td className="px-4 py-3 whitespace-nowrap">
                              <div className="flex flex-col gap-0.5">
                                <Badge tone="blue" className="w-fit max-w-[140px]">
                                  <span className="truncate">
                                    {finding.short_code ?? finding.entity_id}
                                  </span>
                                </Badge>
                                <span className="font-mono text-[10px] text-slate-500">
                                  {finding.entity_type}
                                  {finding.short_code ? ` · ${finding.entity_id}` : ''}
                                </span>
                              </div>
                            </td>

                            <td
                              className="px-4 py-3 text-right font-mono tabular-nums whitespace-nowrap"
                              data-testid={`finding-precision-${finding.finding_id}`}
                            >
                              <span
                                className={
                                  finding.rule_precision >= 0.75
                                    ? 'text-emerald-300'
                                    : finding.rule_precision >= 0.5
                                      ? 'text-amber-300'
                                      : 'text-rose-300'
                                }
                              >
                                {formatPrecisionPct(finding.rule_precision)}
                              </span>
                            </td>

                            <td className="px-4 py-3">
                              <div className="flex flex-wrap items-center gap-1.5">
                                {finding.claimed_value && (
                                  <span
                                    title={`Claimed: ${finding.claimed_value}`}
                                    className="inline-flex max-w-[200px] items-center gap-1 rounded border border-amber-400/25 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-200"
                                  >
                                    <span className="shrink-0 text-amber-400/80">Claimed:</span>
                                    <span className="truncate">{finding.claimed_value}</span>
                                  </span>
                                )}
                                {finding.observed_value && (
                                  <span
                                    title={`Observed: ${finding.observed_value}`}
                                    className="inline-flex max-w-[200px] items-center gap-1 rounded border border-[#93b4ff]/25 bg-[#93b4ff]/10 px-2 py-0.5 font-mono text-[10px] text-[#c9dbff]"
                                  >
                                    <span className="shrink-0 text-[#93b4ff]/80">Observed:</span>
                                    <span className="truncate">{finding.observed_value}</span>
                                  </span>
                                )}
                                {!finding.claimed_value && !finding.observed_value && (
                                  <span className="text-slate-500">—</span>
                                )}
                              </div>
                            </td>
                          </tr>

                          {isExpanded && (
                            <tr
                              data-testid={`finding-detail-${finding.finding_id}`}
                              className="bg-black/45"
                            >
                              <td colSpan={5} className="px-6 py-4">
                                <div className="space-y-4 rounded-lg border border-white/[0.08] bg-[#070a10] p-4">
                                  <div className="space-y-1.5">
                                    <div className="font-mono text-[10px] tracking-wider uppercase text-slate-400">
                                      Summary
                                    </div>
                                    <p className="text-xs leading-relaxed text-slate-200">
                                      {finding.summary}
                                    </p>
                                  </div>

                                  {(finding.claimed_value || finding.observed_value) && (
                                    <div className="grid gap-3 md:grid-cols-2">
                                      <div className="min-w-0 rounded-lg border border-amber-400/20 bg-amber-500/[0.05] p-3">
                                        <div className="font-mono text-[10px] uppercase text-amber-300/90">
                                          Claimed Value
                                        </div>
                                        <div className="mt-1 break-words font-mono text-xs text-amber-100">
                                          {finding.claimed_value ?? '—'}
                                        </div>
                                      </div>
                                      <div className="min-w-0 rounded-lg border border-[#93b4ff]/25 bg-[#93b4ff]/[0.06] p-3">
                                        <div className="font-mono text-[10px] uppercase text-[#93b4ff]">
                                          Observed Value
                                        </div>
                                        <div className="mt-1 break-words font-mono text-xs text-slate-100">
                                          {finding.observed_value ?? '—'}
                                        </div>
                                      </div>
                                    </div>
                                  )}

                                  {finding.remediation && (
                                    <div className="rounded-lg border border-emerald-400/20 bg-emerald-500/[0.05] p-3">
                                      <div className="font-mono text-[10px] uppercase text-emerald-300/90">
                                        Recommended Remediation
                                      </div>
                                      <p className="mt-1 text-xs leading-relaxed text-emerald-100/90">
                                        {finding.remediation}
                                      </p>
                                    </div>
                                  )}

                                  {evidenceKeys.length > 0 && (
                                    <div className="min-w-0 space-y-1.5">
                                      <div className="font-mono text-[10px] uppercase text-slate-400">
                                        Structured Evidence
                                      </div>
                                      <pre className="max-h-48 overflow-auto rounded-lg border border-white/[0.07] bg-black/70 p-3 font-mono text-[11px] text-slate-300">
                                        {JSON.stringify(finding.evidence, null, 2)}
                                      </pre>
                                    </div>
                                  )}

                                  {/* Inline Supervised Feedback Loop */}
                                  <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-3">
                                    <input
                                      type="text"
                                      value={feedbackNotes[finding.finding_id] ?? ''}
                                      onChange={(e) =>
                                        setFeedbackNotes((prev) => ({
                                          ...prev,
                                          [finding.finding_id]: e.target.value,
                                        }))
                                      }
                                      onClick={(e) => e.stopPropagation()}
                                      placeholder="Optional feedback note for calibration log…"
                                      aria-label={`Feedback note for ${finding.rule_id}`}
                                      className="telemetry-input min-w-[220px] flex-1 text-xs"
                                    />
                                    <div className="flex flex-wrap items-center gap-2">
                                      <button
                                        type="button"
                                        disabled={isSubmittingThis}
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          void handleFeedback(finding, 'confirmed_catch');
                                        }}
                                        className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/35 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-45"
                                      >
                                        <CheckCircle2 className="h-3.5 w-3.5" />
                                        Confirm Catch (TP)
                                      </button>
                                      <button
                                        type="button"
                                        disabled={isSubmittingThis}
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          void handleFeedback(finding, 'false_positive');
                                        }}
                                        className="inline-flex items-center gap-1.5 rounded-lg border border-rose-400/35 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-45"
                                      >
                                        <XCircle className="h-3.5 w-3.5" />
                                        False Positive (FP)
                                      </button>
                                      <button
                                        type="button"
                                        disabled={isSubmittingThis}
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          void handleFeedback(finding, 'acknowledged');
                                        }}
                                        className="telemetry-btn-secondary"
                                      >
                                        <EyeOff className="h-3.5 w-3.5" />
                                        Acknowledge
                                      </button>
                                    </div>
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

          {/* Learned Project Baselines & Calibration Panel */}
          <div className="telemetry-panel space-y-4 p-4" data-testid="learned-baselines-panel">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.075] pb-3">
              <div className="flex items-center gap-2">
                <Brain className="h-4 w-4 text-emerald-400" />
                <div>
                  <h2 className="text-sm font-medium text-white">
                    Learned Project Baselines &amp; Bayesian Calibration
                  </h2>
                  <p className="text-[11px] text-slate-400">
                    Empirical distributions fitted from verified runs and Beta-Binomial rule
                    precision updated from human feedback.
                  </p>
                </div>
              </div>
              {learned && (
                <span className="font-mono text-[10.5px] text-slate-500">
                  {learned.schema_version} · updated {formatTimestamp(learned.updated_at)}
                </span>
              )}
            </div>

            <div className="grid gap-4 lg:grid-cols-3">
              {/* Tokenizer Bytes/Token */}
              <div className="rounded-lg border border-white/[0.07] bg-[#06080c] p-3.5">
                <div className="prime-axis-kicker">TOKENIZER BYTES / TOKEN</div>
                {learned?.bytes_per_token_profile ? (
                  <div className="mt-2 space-y-1.5 font-mono tabular-nums">
                    <div className="text-base font-semibold text-white">
                      {learned.bytes_per_token_profile.median.toFixed(3)}{' '}
                      <span className="text-xs font-normal text-slate-400">
                        ± {learned.bytes_per_token_profile.mad.toFixed(3)} MAD
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400">
                      n={learned.bytes_per_token_profile.n_samples} samples · p05–p95:{' '}
                      <span className="text-slate-200">
                        {learned.bytes_per_token_profile.p05.toFixed(2)}–
                        {learned.bytes_per_token_profile.p95.toFixed(2)}
                      </span>
                    </div>
                    <div className="text-[10.5px] text-slate-500">
                      mean {learned.bytes_per_token_profile.mean.toFixed(3)} · std{' '}
                      {learned.bytes_per_token_profile.std.toFixed(3)}
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    Needs ≥4 verified runs with step metrics to fit tokenizer bytes/token baseline.
                  </p>
                )}
              </div>

              {/* Per-SKU MFU & Throughput Envelopes */}
              <div className="rounded-lg border border-white/[0.07] bg-[#06080c] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="prime-axis-kicker">PER-SKU MFU &amp; THROUGHPUT</span>
                  <Cpu className="h-3.5 w-3.5 text-slate-500" />
                </div>
                {skuKeys.length === 0 ? (
                  <p className="mt-2 text-xs text-slate-500">
                    No per-SKU hardware baselines fitted yet. Run Scan &amp; Learn on verified runs.
                  </p>
                ) : (
                  <div className="mt-2 space-y-2">
                    {skuKeys.map((sku) => {
                      const mfuProf = learned?.mfu_by_sku?.[sku];
                      const thrProf = learned?.gpu_hr_per_e18_flops_by_sku?.[sku];
                      return (
                        <div
                          key={sku}
                          className="rounded border border-white/[0.06] bg-black/40 px-2.5 py-2 font-mono text-[11px] tabular-nums"
                        >
                          <div className="truncate font-semibold text-[#b4ccff]" title={sku}>
                            {sku}
                          </div>
                          {mfuProf && (
                            <div className="mt-0.5 text-slate-300">
                              MFU {(mfuProf.median * 100).toFixed(1)}% ±{' '}
                              {(mfuProf.mad * 100).toFixed(1)}%{' '}
                              <span className="text-slate-500">(n={mfuProf.n_samples})</span>
                            </div>
                          )}
                          {thrProf && (
                            <div className="mt-0.5 text-slate-400">
                              {thrProf.median.toFixed(2)} ± {thrProf.mad.toFixed(2)} GPU-hr/1e18
                              FLOPs <span className="text-slate-500">(n={thrProf.n_samples})</span>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Per-Axis M_FLOP Gain Baselines */}
              <div className="rounded-lg border border-white/[0.07] bg-[#06080c] p-3.5">
                <div className="prime-axis-kicker">PER-AXIS M_FLOP GAIN BASELINES</div>
                {axisGainEntries.length === 0 ? (
                  <p className="mt-2 text-xs text-slate-500">
                    No per-axis M_FLOP gain envelopes fitted yet.
                  </p>
                ) : (
                  <div className="mt-2 space-y-2">
                    {axisGainEntries.map(([axis, prof]) => (
                      <div
                        key={axis}
                        className="flex flex-wrap items-center justify-between gap-2 rounded border border-white/[0.06] bg-black/40 px-2.5 py-2 font-mono text-[11px] tabular-nums"
                      >
                        <span className="font-semibold text-emerald-300">{axis}</span>
                        <div className="text-right text-slate-200">
                          <span>med {formatExpMultiplier(prof.median)}</span>
                          <span className="mx-1.5 text-slate-600">·</span>
                          <span className="text-[#b4ccff]">
                            p95 {formatExpMultiplier(prof.p95)}
                          </span>
                          <span className="ml-1.5 text-slate-500">(n={prof.n_samples})</span>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>

            {/* Per-Rule Bayesian Calibration Table */}
            <div className="rounded-lg border border-white/[0.07] bg-[#06080c] p-3.5">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="prime-axis-kicker">PER-RULE BAYESIAN CALIBRATION</span>
                <span className="font-mono text-[10.5px] text-slate-500">
                  {calibrationEntries.length} calibrated rule
                  {calibrationEntries.length === 1 ? '' : 's'}
                </span>
              </div>
              {calibrationEntries.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No feedback recorded yet. Expand any finding above to confirm true catches or mark
                  false positives to adapt rule precision and thresholds.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-white/[0.07] font-mono text-[10px] uppercase text-slate-400">
                      <tr>
                        <th className="px-3 py-2">Rule ID</th>
                        <th className="px-3 py-2 text-right">TP</th>
                        <th className="px-3 py-2 text-right">FP</th>
                        <th className="px-3 py-2 text-right">Ack</th>
                        <th className="px-3 py-2 text-right">Precision</th>
                        <th className="px-3 py-2 text-right">Threshold Scale</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.05] font-mono text-[11px] tabular-nums">
                      {calibrationEntries.map((cal) => (
                        <tr key={cal.rule_id} className="hover:bg-white/[0.02]">
                          <td className="px-3 py-2 font-semibold text-[#b4ccff]">{cal.rule_id}</td>
                          <td className="px-3 py-2 text-right text-emerald-300">
                            {cal.true_positives}
                          </td>
                          <td className="px-3 py-2 text-right text-rose-300">
                            {cal.false_positives}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-400">
                            {cal.acknowledged}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-100">
                            {(cal.precision * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right text-amber-300">
                            {cal.threshold_scale.toFixed(2)}x
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>

          {/* Operator / Agent Reliability Ledger */}
          <div className="telemetry-panel overflow-hidden" data-testid="operator-reliability-panel">
            <div className="flex items-center justify-between gap-2 border-b border-white/[0.075] px-4 py-3.5">
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-[#93b4ff]" />
                <h2 className="text-sm font-medium text-white">
                  Operator / Agent Reliability Ledger ({report.operator_reliability.length})
                </h2>
              </div>
              <span className="font-mono text-[10.5px] text-slate-500">
                Grouped by experiment / run creator
              </span>
            </div>

            {report.operator_reliability.length === 0 ? (
              <div className="px-4 py-8 text-center text-xs text-slate-500">
                No operator or agent reliability records available yet.
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-white/[0.075] bg-black/50 font-mono text-[10px] tracking-wider uppercase text-slate-400">
                    <tr>
                      <th className="px-4 py-2.5">Actor</th>
                      <th className="px-4 py-2.5 text-right">Experiments</th>
                      <th className="px-4 py-2.5 text-right">Runs</th>
                      <th className="px-4 py-2.5 text-right">Verified</th>
                      <th className="px-4 py-2.5 text-right">Flagged</th>
                      <th className="px-4 py-2.5 text-right">Suspect</th>
                      <th className="px-4 py-2.5 text-right">Crit / Warn</th>
                      <th className="px-4 py-2.5 text-right">Mean Trust Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05] font-mono text-[11px] tabular-nums">
                    {report.operator_reliability.map((op) => (
                      <tr key={op.actor} className="hover:bg-white/[0.025]">
                        <td className="px-4 py-2.5 font-semibold text-slate-100">{op.actor}</td>
                        <td className="px-4 py-2.5 text-right text-slate-300">
                          {op.experiments_count}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-300">{op.runs_count}</td>
                        <td className="px-4 py-2.5 text-right text-emerald-300">
                          {op.verified_entities}
                        </td>
                        <td className="px-4 py-2.5 text-right text-amber-300">
                          {op.flagged_entities}
                        </td>
                        <td className="px-4 py-2.5 text-right text-rose-300">
                          {op.suspect_entities}
                        </td>
                        <td className="px-4 py-2.5 text-right whitespace-nowrap">
                          <span className="text-rose-300">{op.critical_findings}</span>
                          <span className="mx-1 text-slate-600">/</span>
                          <span className="text-amber-300">{op.warning_findings}</span>
                        </td>
                        <td
                          className={`px-4 py-2.5 text-right font-semibold ${trustScoreToneClass(op.mean_trust_score)}`}
                        >
                          {op.mean_trust_score.toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          {/* Teach Custom Project Rule Panel */}
          <div className="telemetry-panel p-4" data-testid="custom-rules-panel">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.075] pb-3">
              <div className="flex items-center gap-2">
                <Plus className="h-4 w-4 text-[#93b4ff]" />
                <div>
                  <h2 className="text-sm font-medium text-white">Teach Custom Project Rule</h2>
                  <p className="text-[11px] text-slate-400">
                    Define deterministic domain invariants enforced on every run or experiment scan.
                  </p>
                </div>
              </div>
              <span className="font-mono text-[10.5px] text-slate-500">
                {learned?.custom_rules.length ?? 0} active rule
                {(learned?.custom_rules.length ?? 0) === 1 ? '' : 's'}
              </span>
            </div>

            {ruleError && (
              <div className="mb-4">
                <ErrorBanner title="Custom Rule Operation Failed" message={ruleError} />
              </div>
            )}

            <div className="grid gap-5 lg:grid-cols-12">
              <form
                onSubmit={handleTeachRule}
                className="space-y-3 rounded-lg border border-white/[0.07] bg-[#06080c] p-3.5 lg:col-span-6"
              >
                <div className="grid gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="custom-rule-id"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Rule ID
                    </label>
                    <input
                      id="custom-rule-id"
                      type="text"
                      required
                      value={ruleId}
                      onChange={(e) => setRuleId(e.target.value)}
                      placeholder="MAX_PROXY_BPB_FLOOR"
                      className="telemetry-input w-full font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-target"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Target
                    </label>
                    <select
                      id="custom-rule-target"
                      value={ruleTarget}
                      onChange={(e) => setRuleTarget(e.target.value as CustomRuleTarget)}
                      className="telemetry-input w-full font-mono text-xs"
                    >
                      <option value="run">run</option>
                      <option value="experiment">experiment</option>
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="custom-rule-title"
                    className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                  >
                    Rule Title
                  </label>
                  <input
                    id="custom-rule-title"
                    type="text"
                    required
                    value={ruleTitle}
                    onChange={(e) => setRuleTitle(e.target.value)}
                    placeholder="Proxy BPB sanity floor (>= 0.70)"
                    className="telemetry-input w-full text-xs"
                  />
                </div>

                <div className="grid gap-3 sm:grid-cols-3">
                  <div>
                    <label
                      htmlFor="custom-rule-field"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Field Name
                    </label>
                    <input
                      id="custom-rule-field"
                      type="text"
                      required
                      value={ruleFieldName}
                      onChange={(e) => setRuleFieldName(e.target.value)}
                      placeholder="final_uncheatable_bpb"
                      className="telemetry-input w-full font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-operator"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Operator
                    </label>
                    <select
                      id="custom-rule-operator"
                      value={ruleOperator}
                      onChange={(e) => setRuleOperator(e.target.value as CustomRuleOperator)}
                      className="telemetry-input w-full font-mono text-xs"
                    >
                      {CUSTOM_RULE_OPERATORS.map((op) => (
                        <option key={op} value={op}>
                          {op}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-threshold"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Threshold Value
                    </label>
                    <input
                      id="custom-rule-threshold"
                      type="text"
                      required
                      value={ruleThreshold}
                      onChange={(e) => setRuleThreshold(e.target.value)}
                      placeholder="0.70"
                      className="telemetry-input w-full font-mono text-xs"
                    />
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-4">
                  <div>
                    <label
                      htmlFor="custom-rule-severity"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      Severity
                    </label>
                    <select
                      id="custom-rule-severity"
                      value={ruleSeverity}
                      onChange={(e) => setRuleSeverity(e.target.value as IntegritySeverity)}
                      className="telemetry-input w-full font-mono text-xs"
                    >
                      <option value="critical">critical</option>
                      <option value="warning">warning</option>
                      <option value="info">info</option>
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-axis"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      When Axis
                    </label>
                    <select
                      id="custom-rule-axis"
                      value={ruleWhenAxis}
                      onChange={(e) => setRuleWhenAxis(e.target.value)}
                      className="telemetry-input w-full font-mono text-xs"
                    >
                      <option value="">Any axis</option>
                      {EXPERIMENT_AXES.map((axis) => (
                        <option key={axis} value={axis}>
                          {axis}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-tier"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      When Tier
                    </label>
                    <input
                      id="custom-rule-tier"
                      type="text"
                      value={ruleWhenTier}
                      onChange={(e) => setRuleWhenTier(e.target.value)}
                      placeholder="T1_proxy"
                      className="telemetry-input w-full font-mono text-xs"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="custom-rule-verdict"
                      className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                    >
                      When Verdict
                    </label>
                    <select
                      id="custom-rule-verdict"
                      value={ruleWhenVerdict}
                      onChange={(e) => setRuleWhenVerdict(e.target.value)}
                      className="telemetry-input w-full font-mono text-xs"
                    >
                      <option value="">Any verdict</option>
                      {VERDICT_OPTIONS.map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="custom-rule-rationale"
                    className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                  >
                    Rationale
                  </label>
                  <input
                    id="custom-rule-rationale"
                    type="text"
                    value={ruleRationale}
                    onChange={(e) => setRuleRationale(e.target.value)}
                    placeholder="Values < 0.70 on T1_proxy usually indicate eval contamination."
                    className="telemetry-input w-full text-xs"
                  />
                </div>

                <div className="flex justify-end pt-1">
                  <button
                    type="submit"
                    disabled={
                      ruleSubmitting ||
                      !ruleId.trim() ||
                      !ruleTitle.trim() ||
                      !ruleFieldName.trim() ||
                      !ruleThreshold.trim()
                    }
                    className="telemetry-btn-primary"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    {ruleSubmitting ? 'Teaching…' : 'Teach Rule'}
                  </button>
                </div>
              </form>

              {/* Active Custom Rules List */}
              <div className="space-y-2.5 lg:col-span-6">
                <div className="prime-axis-kicker">ACTIVE CUSTOM PROJECT RULES</div>
                {!learned || learned.custom_rules.length === 0 ? (
                  <div className="rounded-lg border border-dashed border-white/10 bg-[#06080c] p-6 text-center text-xs text-slate-500">
                    No custom project rules configured yet. Teach a rule on the left to enforce
                    lab-specific invariants automatically.
                  </div>
                ) : (
                  <div className="max-h-80 space-y-2 overflow-y-auto pr-1">
                    {learned.custom_rules.map((rule) => (
                      <div
                        key={rule.rule_id}
                        data-testid={`custom-rule-card-${rule.rule_id}`}
                        className="rounded-lg border border-white/[0.08] bg-[#06080c] p-3 text-xs"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-mono font-semibold text-[#b4ccff]">
                                {rule.rule_id}
                              </span>
                              <SeverityBadge severity={rule.severity} />
                              <Badge tone="slate">{rule.target}</Badge>
                              {rule.when_axis && <Badge tone="cyan">axis:{rule.when_axis}</Badge>}
                              {rule.when_tier && <Badge tone="blue">tier:{rule.when_tier}</Badge>}
                              {rule.when_verdict && (
                                <Badge tone="violet">verdict:{rule.when_verdict}</Badge>
                              )}
                            </div>
                            <div className="mt-1 font-medium text-slate-100">{rule.title}</div>
                            <div className="mt-1 font-mono text-[11px] text-emerald-300">
                              {rule.field_name} {rule.operator} {String(rule.threshold_value)}
                            </div>
                            {rule.rationale && (
                              <p className="mt-1 text-[11px] text-slate-400">{rule.rationale}</p>
                            )}
                          </div>
                          <button
                            type="button"
                            disabled={deletingRuleId === rule.rule_id}
                            aria-label={`Delete rule ${rule.rule_id}`}
                            onClick={() => void handleDeleteRule(rule.rule_id)}
                            className="inline-flex shrink-0 items-center gap-1 rounded-md border border-rose-500/30 bg-rose-500/10 px-2 py-1 font-mono text-[10px] text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-45"
                          >
                            <Trash2 className="h-3 w-3" />
                            Delete
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
