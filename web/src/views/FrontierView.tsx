import { useEffect, useMemo, useState } from 'react';
import {
  ChevronDown,
  Crosshair,
  Filter,
  Layers,
  Maximize2,
  Minimize2,
  Search,
  SlidersHorizontal,
  TrendingDown,
  Upload,
  X,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  CptFrontierPolicy,
  FrontierInternalSeries,
  FrontierViewResponse,
  FrontierXAxis,
} from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Popover } from '../components/Popover';
import { Badge } from '../components/StatusBadges';
import { buildFrontierChart } from './frontier/chart';
import { AXIS_LABELS, lossBounds, prepareFrontier, type LossScale } from './frontier/data';
import { ExperimentInspector } from './frontier/ExperimentInspector';
import { LossComparison } from './frontier/LossComparison';
import { Promotions } from './frontier/Promotions';
import { RunExplorer } from './frontier/RunExplorer';
import './frontier/frontier.css';

interface FrontierViewProps {
  refreshToken: number;
  onIngest?: () => void;
}

const DEFAULT_CACHE_KEY = '/api/views/frontier?x_axis=direct_flops';

export function FrontierView({ refreshToken, onIngest }: FrontierViewProps) {
  const [axis, setAxis] = useState<FrontierXAxis>('direct_flops');
  const [suiteInput, setSuiteInput] = useState('');
  const [suite, setSuite] = useState('');
  const [domain, setDomain] = useState('');
  const [data, setData] = useState(() =>
    reishiApi.peekCache<FrontierViewResponse>(DEFAULT_CACHE_KEY),
  );
  const [loading, setLoading] = useState(!data);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [loss, setLoss] = useState<number | null>(null);
  const [scale, setScale] = useState<LossScale>('focused');
  const [relative, setRelative] = useState(false);
  const [sliders, setSliders] = useState(false);
  const [labels, setLabels] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [paretoOnly, setParetoOnly] = useState(false);
  const [cptPolicy, setCptPolicy] = useState<CptFrontierPolicy>('accounted_only');
  const [filter, setFilter] = useState('');
  const [inspectMode, setInspectMode] = useState(false);
  const [inspected, setInspected] = useState<FrontierInternalSeries | null>(null);

  useEffect(() => {
    let current = true;
    const params = new URLSearchParams();
    if (suite) params.set('eval_suite_id', suite);
    if (domain) params.set('domain', domain);
    params.set('x_axis', axis);
    if (cptPolicy !== 'accounted_only') params.set('cpt_policy', cptPolicy);
    const cached = reishiApi.peekCache<FrontierViewResponse>(`/api/views/frontier?${params}`);
    if (cached) setData(cached);
    setLoading(!cached);
    setError(null);
    void reishiApi
      .getFrontierView({
        evalSuiteId: suite || undefined,
        domain: domain || undefined,
        xAxis: axis,
        cptPolicy,
      })
      .then((result) => {
        if (current) setData(result);
      })
      .catch((err) => {
        if (current) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (current) setLoading(false);
      });
    return () => {
      current = false;
    };
  }, [suite, domain, axis, cptPolicy, refreshToken, retry]);

  const axes = useMemo(
    () =>
      Array.from(
        new Set(data?.internal_series.flatMap((run) => (run.axis ? [run.axis] : [])) ?? []),
      ).sort(),
    [data],
  );
  const prepared = useMemo(
    () => (data ? prepareFrontier(data, axis, paretoOnly, filter) : null),
    [data, axis, paretoOnly, filter],
  );
  const bounds = useMemo(
    () =>
      prepared?.losses.length
        ? lossBounds(prepared.losses, scale, prepared.leader?.best.bpb)
        : null,
    [prepared, scale],
  );
  const target =
    loss != null &&
    bounds &&
    prepared &&
    loss >= prepared.losses[0] &&
    loss <= Math.min(bounds.max, prepared.losses[prepared.losses.length - 1])
      ? loss
      : prepared?.target;
  const anchor = data?.x_axis === axis ? data.active_anchor : null;
  const canUseRelative = axis !== 'wallclock' && !!prepared?.leader;
  const chart = useMemo(
    () =>
      prepared && bounds && target != null
        ? buildFrontierChart({
            data: prepared,
            bounds,
            axis,
            scale,
            anchor,
            target,
            relative: relative && canUseRelative,
            sliders,
            labels,
          })
        : null,
    [prepared, bounds, axis, scale, anchor, target, relative, canUseRelative, sliders, labels],
  );

  function chooseSuite(next: string) {
    setSuite(next);
    setDomain('');
    setFilter('');
    setLoss(null);
  }

  function resetFilters() {
    setSuiteInput('');
    chooseSuite('');
    setParetoOnly(false);
    setCptPolicy('accounted_only');
    setAxis('direct_flops');
  }

  function changeLoss(value: number) {
    if (!prepared?.losses.length || !bounds) return;
    const losses = prepared.losses;
    if (value > bounds.max) setScale('full');
    setLoss(Math.max(losses[0], Math.min(value, losses[losses.length - 1])));
  }

  const showDomain = (data?.available_domains?.length ?? 0) > 1 || domain;
  const hasFilters = suite || domain || filter || paretoOnly || cptPolicy !== 'accounted_only';
  const excludedCptCount = data?.excluded_unaccounted_cpt_runs?.length ?? 0;
  const multiSuite = suite === '__all__';
  const multiDomain = domain === '__all__';
  const runCount = prepared ? new Set(prepared.runs.map((r) => r.run_id)).size : 0;
  const candidateCount = prepared ? prepared.runs.length - prepared.paretoCount : 0;
  const hasData = data && (data.internal_series.length || data.external_models.length);

  return (
    <div className="space-y-5">
      <div className="frontier-heading">
        <div>
          <h1 className="page-title">Compute frontier</h1>
          <div
            className="mt-1.5 flex flex-wrap items-center gap-2 text-[13px] text-slate-400"
            aria-live="polite"
          >
            {loading
              ? 'Loading evaluations…'
              : error
                ? 'Evaluations unavailable'
                : prepared && (
                    <>
                      <span>
                        {runCount} {runCount === 1 ? 'run' : 'runs'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {prepared.paretoCount} Pareto{' '}
                        {multiSuite || multiDomain
                          ? 'series'
                          : prepared.paretoCount === 1
                            ? 'run'
                            : 'runs'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {prepared.losses.length} {prepared.losses.length === 1 ? 'point' : 'points'}
                      </span>
                      {data?.bootstrap_mode && <Badge tone="amber">Bootstrap mode</Badge>}
                      {excludedCptCount > 0 && cptPolicy === 'accounted_only' && (
                        <Badge tone="slate">
                          {excludedCptCount} unaccounted CPT {excludedCptCount === 1 ? 'run' : 'runs'} excluded
                        </Badge>
                      )}
                    </>
                  )}
          </div>
        </div>
        {data && (
          <form
            className="frontier-filters"
            onSubmit={(event) => {
              event.preventDefault();
              chooseSuite(suiteInput.trim());
            }}
          >
            {data?.available_eval_suites?.length ? (
              <label className="filter-select">
                <Layers size={15} />
                <select
                  value={suite || data.eval_suite_id}
                  aria-label="Evaluation suite selector"
                  onChange={(e) => chooseSuite(e.target.value)}
                >
                  {data.available_eval_suites.map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                  <option value="__all__">All suites</option>
                </select>
                <ChevronDown size={14} />
              </label>
            ) : (
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                {data?.eval_suite_id && (
                  <span className="text-xs text-slate-300">suite: {data.eval_suite_id}</span>
                )}
                <input
                  type="text"
                  value={suiteInput}
                  onChange={(e) => setSuiteInput(e.target.value)}
                  placeholder="Evaluation suite ID"
                  aria-label="Evaluation suite ID filter"
                  className="telemetry-input w-44"
                />
                <button type="submit" className="telemetry-btn-secondary">
                  Apply
                </button>
              </div>
            )}
            {showDomain && (
              <label className="filter-select">
                <span>Domain</span>
                <select
                  value={domain || data?.domain || 'overall'}
                  aria-label="Evaluation domain selector"
                  onChange={(e) => {
                    setDomain(e.target.value);
                    setFilter('');
                    setLoss(null);
                  }}
                >
                  {data?.available_domains?.map((value) => (
                    <option key={value} value={value}>
                      {value.charAt(0).toUpperCase() + value.slice(1)}
                    </option>
                  ))}
                  <option value="__all__">All domains</option>
                </select>
                <ChevronDown size={14} />
              </label>
            )}
            {!!hasData && (
              <>
                <label className="filter-select">
                  <Filter size={14} />
                  <select
                    value={filter}
                    aria-label="Filter frontier by axis"
                    onChange={(e) => {
                      setFilter(e.target.value);
                      setLoss(null);
                    }}
                  >
                    <option value="">All axes</option>
                    {axes.map((value) => (
                      <option key={value} value={value}>
                        {value.replaceAll('_', ' ')}
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={14} />
                </label>
                <label className="filter-select">
                  <span>Origin</span>
                  <select
                    value={cptPolicy}
                    aria-label="Training origin policy"
                    onChange={(e) => {
                      setCptPolicy(e.target.value as CptFrontierPolicy);
                      setLoss(null);
                    }}
                  >
                    <option value="accounted_only">Accounted cumulative</option>
                    <option value="from_scratch_only">From-scratch only</option>
                    <option value="all">All incl. unaccounted CPT</option>
                  </select>
                  <ChevronDown size={14} />
                </label>
                <button
                  type="button"
                  className="telemetry-btn-secondary aria-pressed:border-[#56dbbc]/40 aria-pressed:text-emerald-300"
                  aria-pressed={paretoOnly}
                  title={paretoOnly ? 'Include candidate runs' : 'Show only Pareto runs'}
                  onClick={() => {
                    setParetoOnly(!paretoOnly);
                    setLoss(null);
                  }}
                >
                  <TrendingDown size={15} />
                  {paretoOnly ? 'Frontier Only' : 'All Runs'}
                </button>
              </>
            )}
            {hasFilters && (
              <button
                type="button"
                className="icon-btn"
                title="Reset filters"
                aria-label="Reset filters"
                onClick={resetFilters}
              >
                <X size={16} />
              </button>
            )}
          </form>
        )}
      </div>

      {error ? (
        <ErrorBanner
          title="Could not load evaluations"
          message={error}
          onRetry={() => setRetry((n) => n + 1)}
        />
      ) : loading || !data ? (
        <div
          role="status"
          className="telemetry-panel flex h-80 items-center justify-center gap-3 text-sm text-slate-400"
        >
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-600 border-t-[#a6bcff]" />
          Loading frontier telemetry…
        </div>
      ) : !chart || !prepared || !bounds || target == null ? (
        <EmptyState
          icon={<TrendingDown className="h-5 w-5" />}
          title={
            hasFilters || hasData || axis !== 'direct_flops'
              ? 'No points match this selection'
              : 'No Frontier Runs or External Reference Models Yet'
          }
          description="Select a different suite or ingest evaluations with measured loss and compute to compare runs."
          commandHint="reishi ingest --help"
          action={
            hasFilters || axis !== 'direct_flops' ? (
              <button type="button" className="telemetry-btn-secondary" onClick={resetFilters}>
                Reset filters
              </button>
            ) : (
              onIngest && (
                <button type="button" className="telemetry-btn-primary" onClick={onIngest}>
                  <Upload size={15} />
                  Ingest data
                </button>
              )
            )
          }
        />
      ) : (
        <>
          <div className={`frontier-grid ${expanded ? 'expanded' : ''}`}>
            <section className="prime-chart-stage frontier-plot">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="section-title">Loss vs. compute</h2>
                <div className="flex flex-wrap items-center gap-1.5">
                  <div className="segmented" role="group" aria-label="Compute axis">
                    {(Object.keys(AXIS_LABELS) as FrontierXAxis[]).map((value) => (
                      <button
                        key={value}
                        type="button"
                        aria-pressed={axis === value}
                        onClick={() => {
                          setAxis(value);
                          setLoss(null);
                        }}
                      >
                        {AXIS_LABELS[value]}
                      </button>
                    ))}
                  </div>
                  <Popover label="Chart settings" trigger={<SlidersHorizontal size={16} />}>
                    <h3 className="mb-2 font-medium text-white">Loss scale</h3>
                    <div
                      role="group"
                      aria-label="Frontier Y-axis scale"
                      className="segmented w-full"
                    >
                      {(['focused', 'full', 'log'] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          aria-pressed={scale === mode}
                          onClick={() => {
                            setScale(mode);
                            setLoss(null);
                          }}
                        >
                          {mode === 'focused' ? 'Focused' : mode === 'full' ? 'Full' : 'Log'}
                        </button>
                      ))}
                    </div>
                    <div className="mt-4 space-y-3">
                      {canUseRelative && (
                        <label className="flex items-center gap-2">
                          <input
                            type="checkbox"
                            checked={relative}
                            onChange={(e) => setRelative(e.target.checked)}
                          />
                          Relative FLOPs (leader = 1×)
                        </label>
                      )}
                      <label className="flex items-center gap-2">
                        <input
                          type="checkbox"
                          checked={labels}
                          onChange={(e) => setLabels(e.target.checked)}
                        />
                        Pareto run labels
                      </label>
                      <label className="flex items-center gap-2">
                        <input
                          type="checkbox"
                          checked={sliders}
                          onChange={(e) => setSliders(e.target.checked)}
                        />
                        Axis zoom sliders
                      </label>
                    </div>
                  </Popover>
                  <button
                    type="button"
                    className="icon-btn"
                    aria-pressed={expanded}
                    onClick={() => setExpanded(!expanded)}
                    aria-label={expanded ? 'Restore chart' : 'Expand chart'}
                    title={expanded ? 'Restore chart' : 'Expand chart'}
                  >
                    {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
                  </button>
                </div>
              </div>

              <div className="plot-legend">
                {prepared.leader && (
                  <span>
                    <i className="legend-leader" />
                    Leading run
                  </span>
                )}
                {prepared.paretoCount > 1 && (
                  <span>
                    <i className="legend-pareto" />
                    Other Pareto
                  </span>
                )}
                {candidateCount > (prepared.paretoCount ? 0 : 1) && (
                  <span>
                    <i className="legend-candidate" />
                    Candidate
                  </span>
                )}
                {anchor && (
                  <span>
                    <i className="legend-anchor" />
                    Anchor
                  </span>
                )}
                {prepared.external.some((m) => m.flops_source_type === 'published') && (
                  <span>● Published</span>
                )}
                {prepared.external.some((m) => m.flops_source_type !== 'published') && (
                  <span>◇ Estimated</span>
                )}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-1 text-xs text-slate-400">
                <span>Bits per byte (BPB) ↓</span>
                {bounds.hidden > 0 ? (
                  <button
                    type="button"
                    className="text-[12px] hover:underline"
                    onClick={() => setScale('full')}
                  >
                    {bounds.hidden} {bounds.hidden === 1 ? 'point' : 'points'} above range ·{' '}
                    <span className="text-[#abc1ff]">Show all</span>
                  </button>
                ) : (
                  scale !== 'focused' && (
                    <button
                      type="button"
                      className="text-[12px] text-[#abc1ff] hover:underline"
                      onClick={() => {
                        setScale('focused');
                        setLoss(null);
                      }}
                    >
                      Return to focused view
                    </button>
                  )
                )}
              </div>
              <EChart
                option={chart}
                height={expanded ? 'min(66vh, 800px)' : 'clamp(320px, 40vh, 520px)'}
                testId="frontier-chart"
                ariaLabel={`Frontier chart BPB vs ${AXIS_LABELS[axis]}`}
                zoomKey={JSON.stringify([axis, scale, suite, domain, filter, paretoOnly, relative])}
                onPointClick={(params) => {
                  if (!inspectMode) return;
                  const key = (params.data as { seriesKey?: string } | undefined)?.seriesKey;
                  const run = prepared.runs.find((r) => r.key === key);
                  if (run) setInspected(run);
                }}
                onZrClickY={inspectMode ? undefined : changeLoss}
                footer={
                  <>
                    <div role="group" aria-label="Chart click mode" className="segmented">
                      <button
                        type="button"
                        aria-pressed={!inspectMode}
                        onClick={() => setInspectMode(false)}
                      >
                        <Crosshair size={14} />
                        Crosshair
                      </button>
                      <button
                        type="button"
                        aria-pressed={inspectMode}
                        onClick={() => setInspectMode(true)}
                      >
                        <Search size={14} />
                        Inspect Run
                      </button>
                    </div>
                    <span className="ml-1 hidden text-[12px] xl:block">
                      {inspectMode
                        ? 'Select a point to inspect its run.'
                        : 'Click the plot to set target loss.'}
                    </span>
                  </>
                }
              />
            </section>
            <LossComparison
              data={prepared}
              axis={axis}
              anchor={anchor}
              target={target}
              setTarget={changeLoss}
              inspect={setInspected}
            />
          </div>
          <div className={`grid items-start gap-5 ${prepared.runs.length ? 'xl:grid-cols-2' : ''}`}>
            {prepared.runs.length > 0 && (
              <RunExplorer
                data={prepared}
                axis={axis}
                inspect={setInspected}
                showSuite={multiSuite}
                showDomain={multiDomain}
              />
            )}
            <Promotions items={data.waterfall} />
          </div>
          {inspected && <ExperimentInspector run={inspected} onClose={() => setInspected(null)} />}
        </>
      )}
    </div>
  );
}
