import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsCoreOption } from 'echarts';
import {
  Crosshair,
  Filter,
  Layers,
  Maximize2,
  Minimize2,
  Search,
  SlidersHorizontal,
  TrendingDown,
  X,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  EXPERIMENT_AXES,
  type ExperimentItem,
  type FrontierInternalSeries,
  type FrontierViewResponse,
  type FrontierXAxis,
} from '../api/types';
import { EChart } from '../components/EChart';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, NoveltyBadge, VerdictBadge } from '../components/StatusBadges';
import {
  computeIsoLossCrosshair,
  extractAnchorCurvePoints,
  formatBpb,
  formatMultiplier,
  formatSci,
  formatTimestamp,
  formatWallclockTick,
  formatXValue,
  resolveFrontierPointX,
} from '../utils/format';
import {
  PRIME_COLORS,
  PRIME_MONO_FONT,
  PRIME_SANS_FONT,
  computeEditorialLabelPlacements,
  computeNiceLinearTicks,
  createVerticalCurtainFill,
  formatCompactFlops,
  formatRelativeRatio,
  generateLog125Ticks,
  primeDataZoomSlider,
  primeTooltipBase,
  type EditorialLabelInput,
} from '../utils/primeChartTheme';

interface FrontierViewProps {
  refreshToken: number;
}

const AXIS_LABELS: Record<FrontierXAxis, string> = {
  direct_flops: 'Direct FLOPs',
  all_in_flops: 'All-In FLOPs',
  wallclock: 'Wallclock GPU-hrs',
};

const PARETO_COLORS = PRIME_COLORS.secondaryPareto;
const CANDIDATE_COLORS = PRIME_COLORS.candidate;

function seriesIdentity(run: FrontierInternalSeries): string {
  return `${run.run_id}::${run.eval_suite_id ?? ''}::${run.domain ?? 'overall'}`;
}

const DEFAULT_FRONTIER_CACHE_KEY = '/api/views/frontier?x_axis=direct_flops';

function buildFrontierCacheKey(params: {
  evalSuiteId?: string;
  domain?: string;
  xAxis: FrontierXAxis;
}): string {
  const sp = new URLSearchParams();
  if (params.evalSuiteId && params.evalSuiteId.trim() !== '') {
    sp.set('eval_suite_id', params.evalSuiteId);
  }
  if (params.domain && params.domain.trim() !== '') {
    sp.set('domain', params.domain);
  }
  sp.set('x_axis', params.xAxis);
  return `/api/views/frontier?${sp.toString()}`;
}

export function FrontierView({ refreshToken }: FrontierViewProps) {
  const [xAxis, setXAxis] = useState<FrontierXAxis>('direct_flops');
  const [suiteInput, setSuiteInput] = useState('');
  const [evalSuiteId, setEvalSuiteId] = useState('');
  const [domainFilter, setDomainFilter] = useState('');
  const [data, setData] = useState<FrontierViewResponse | null>(() =>
    reishiApi.peekCache<FrontierViewResponse>(DEFAULT_FRONTIER_CACHE_KEY),
  );
  const [loading, setLoading] = useState<boolean>(
    () => reishiApi.peekCache<FrontierViewResponse>(DEFAULT_FRONTIER_CACHE_KEY) === null,
  );
  const [error, setError] = useState<string | null>(null);
  const [isoLossBpb, setIsoLossBpb] = useState<number | null>(null);
  const [waterfallMode, setWaterfallMode] = useState<'both' | 'flop' | 'wallclock'>('both');
  const [waterfallScale, setWaterfallScale] = useState<'dual' | 'log'>('dual');
  const [yAxisMode, setYAxisMode] = useState<'auto_tight' | 'full' | 'log'>('auto_tight');
  const [relativeFlops, setRelativeFlops] = useState(false);
  const [showSliders, setShowSliders] = useState(false);
  const [tallCharts, setTallCharts] = useState(false);
  const [frontierOnly, setFrontierOnly] = useState(false);
  const [axisFilter, setAxisFilter] = useState('');
  const [clickMode, setClickMode] = useState<'crosshair' | 'inspect'>('crosshair');
  const [inspectedRun, setInspectedRun] = useState<FrontierInternalSeries | null>(null);
  const [inspectedExp, setInspectedExp] = useState<ExperimentItem | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [selectedGenSeq, setSelectedGenSeq] = useState<number | null>(null);

  const openExperimentInspector = useCallback(async (run: FrontierInternalSeries) => {
    setInspectedRun(run);
    setInspectedExp(null);
    setInspectError(null);
    if (!run.experiment_short_code) {
      setInspectLoading(false);
      return;
    }
    setInspectLoading(true);
    try {
      const exp = await reishiApi.getExperiment(run.experiment_short_code);
      setInspectedExp(exp);
    } catch (err) {
      setInspectError(err instanceof Error ? err.message : String(err));
    } finally {
      setInspectLoading(false);
    }
  }, []);

  const closeExperimentInspector = useCallback(() => {
    setInspectedRun(null);
    setInspectedExp(null);
    setInspectError(null);
  }, []);

  const fetchData = useCallback(async () => {
    const cacheKey = buildFrontierCacheKey({
      evalSuiteId: evalSuiteId || undefined,
      domain: domainFilter || undefined,
      xAxis,
    });
    const cached = reishiApi.peekCache<FrontierViewResponse>(cacheKey);
    if (cached) {
      setData(cached);
    } else {
      setLoading(true);
    }
    setError(null);
    try {
      const res = await reishiApi.getFrontierView({
        evalSuiteId: evalSuiteId || undefined,
        domain: domainFilter || undefined,
        xAxis,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [evalSuiteId, domainFilter, xAxis]);

  useEffect(() => {
    void fetchData();
  }, [fetchData, refreshToken]);

  const filteredSeries = useMemo(() => {
    if (!data) return [];
    return data.internal_series.filter((run) => {
      if (frontierOnly && !run.is_pareto_frontier) return false;
      if (axisFilter && run.axis !== axisFilter) return false;
      return true;
    });
  }, [data, frontierOnly, axisFilter]);

  const availableAxes = useMemo(() => {
    const axes = new Set<string>(EXPERIMENT_AXES);
    if (data) {
      for (const s of data.internal_series) {
        if (s.axis) axes.add(s.axis);
      }
    }
    return Array.from(axes);
  }, [data]);

  const bpbStats = useMemo(() => {
    if (!data) return null;
    const values: number[] = [];
    for (const s of filteredSeries) {
      for (const p of s.points) {
        if (Number.isFinite(p.bpb) && p.bpb > 0) values.push(p.bpb);
      }
    }
    if (xAxis !== 'wallclock') {
      for (const m of data.external_models) {
        if (m.bpb !== null && Number.isFinite(m.bpb) && m.bpb > 0) values.push(m.bpb);
      }
    }
    if (values.length === 0) return null;
    const sorted = [...values].sort((a, b) => a - b);
    const min = sorted[0];
    const max = sorted[sorted.length - 1];
    const median = sorted[Math.floor((sorted.length - 1) * 0.5)];
    const p90 = sorted[Math.floor((sorted.length - 1) * 0.9)];
    return { min, max, median, p90 };
  }, [data, filteredSeries, xAxis]);

  const bpbRange = bpbStats ? { min: bpbStats.min, max: bpbStats.max } : null;

  const activeAnchorForAxis = data && data.x_axis === xAxis ? data.active_anchor : null;

  const heroRunInfo = useMemo<{
    run: FrontierInternalSeries;
    bestX: number;
    bestBpb: number;
    pointCount: number;
  } | null>(() => {
    const paretoRuns = filteredSeries.filter((r) => r.is_pareto_frontier);
    const pool = paretoRuns.length > 0 ? paretoRuns : filteredSeries;
    let best: {
      run: FrontierInternalSeries;
      bestX: number;
      bestBpb: number;
      pointCount: number;
    } | null = null;

    for (const run of pool) {
      const valid = run.points
        .map((p) => ({ x: resolveFrontierPointX(p, xAxis), bpb: p.bpb }))
        .filter((p) => Number.isFinite(p.x) && p.x > 0 && Number.isFinite(p.bpb));
      if (valid.length === 0) continue;
      const minPt = valid.reduce((acc, pt) => (pt.bpb < acc.bpb ? pt : acc), valid[0]);
      if (
        best === null ||
        minPt.bpb < best.bestBpb - 1e-6 ||
        (Math.abs(minPt.bpb - best.bestBpb) <= 1e-6 && valid.length > best.pointCount)
      ) {
        best = {
          run,
          bestX: minPt.x,
          bestBpb: minPt.bpb,
          pointCount: valid.length,
        };
      }
    }
    return best;
  }, [filteredSeries, xAxis]);

  // Default Iso-Loss Crosshair cleanly to the Hero Pareto endpoint BPB (Prime Intellect style)
  // while preserving user adjustments inside the active BPB range.
  useEffect(() => {
    if (!bpbStats) {
      setIsoLossBpb(null);
      return;
    }
    setIsoLossBpb((prev) => {
      if (prev !== null && prev >= bpbStats.min - 1e-6 && prev <= bpbStats.max + 1e-6) {
        return prev;
      }
      const target = heroRunInfo ? heroRunInfo.bestBpb : bpbStats.median;
      return Number(target.toFixed(4));
    });
  }, [bpbStats, heroRunInfo]);

  const isoCrosshair = useMemo(() => {
    if (!data || isoLossBpb === null) return null;
    return computeIsoLossCrosshair(
      isoLossBpb,
      filteredSeries,
      activeAnchorForAxis,
      data.external_models,
      xAxis,
    );
  }, [data, filteredSeries, activeAnchorForAxis, isoLossBpb, xAxis]);

  const useRelativeX =
    relativeFlops && xAxis !== 'wallclock' && heroRunInfo !== null && heroRunInfo.bestX > 0;
  const xScaleDivisor = useRelativeX && heroRunInfo ? heroRunInfo.bestX : 1;

  const frontierOption = useMemo<EChartsCoreOption>(() => {
    if (!data) return {};

    // First pass: gather all valid points to compute exact X/Y bounds and collision-free labels.
    const allRawX: number[] = [];
    const allDisplayX: number[] = [];
    const allDots: Array<{ x: number; y: number }> = [];

    const preparedRuns = filteredSeries
      .map((run) => {
        const sortedPts = run.points
          .map((p) => ({ ...p, resolvedX: resolveFrontierPointX(p, xAxis) }))
          .filter((p) => Number.isFinite(p.resolvedX) && p.resolvedX > 0 && Number.isFinite(p.bpb))
          .sort((a, b) => a.resolvedX - b.resolvedX);
        return { run, sortedPts };
      })
      .filter((entry) => entry.sortedPts.length > 0);

    for (const { sortedPts } of preparedRuns) {
      for (const pt of sortedPts) {
        allRawX.push(pt.resolvedX);
        const dx = pt.resolvedX / xScaleDivisor;
        allDisplayX.push(dx);
        allDots.push({ x: dx, y: pt.bpb });
      }
    }

    const publishedExternal =
      xAxis !== 'wallclock'
        ? data.external_models.filter(
            (m) => m.bpb !== null && m.pretrain_flops > 0 && m.flops_source_type === 'published',
          )
        : [];
    const estimatedExternal =
      xAxis !== 'wallclock'
        ? data.external_models.filter(
            (m) => m.bpb !== null && m.pretrain_flops > 0 && m.flops_source_type !== 'published',
          )
        : [];

    for (const m of [...publishedExternal, ...estimatedExternal]) {
      allRawX.push(m.pretrain_flops);
      const dx = m.pretrain_flops / xScaleDivisor;
      allDisplayX.push(dx);
      if (m.bpb !== null) allDots.push({ x: dx, y: m.bpb });
    }

    const minDisplayX = allDisplayX.length > 0 ? Math.min(...allDisplayX) : 1;
    const maxDisplayX = allDisplayX.length > 0 ? Math.max(...allDisplayX) : 10;
    const logXAxis = generateLog125Ticks(minDisplayX, maxDisplayX, 9);

    const ySpec = (() => {
      if (!bpbStats || yAxisMode === 'log') return null;
      const upperBase =
        yAxisMode === 'auto_tight' && bpbStats.max > bpbStats.p90 * 1.6
          ? bpbStats.p90
          : bpbStats.max;
      return computeNiceLinearTicks(bpbStats.min, upperBase, 6, true);
    })();

    const yBoundsMin = ySpec ? ySpec.min : Math.max(0.01, (bpbStats?.min ?? 0.5) * 0.9);
    const yBoundsMax = ySpec ? ySpec.max : (bpbStats?.max ?? 1.5) * 1.1;

    const heroKey = heroRunInfo ? seriesIdentity(heroRunInfo.run) : null;

    // Deterministic 2D collision-free label placements across ALL series
    const labelInputs: EditorialLabelInput[] = [];
    if (heroRunInfo) {
      labelInputs.push({
        id: `hero::${seriesIdentity(heroRunInfo.run)}`,
        text: heroRunInfo.run.run_id,
        x: heroRunInfo.bestX / xScaleDivisor,
        y: heroRunInfo.bestBpb,
        priority: 1000,
        alwaysShow: true,
        preferredPositions: ['bottom', 'right', 'top', 'left', 'bottomRight', 'topRight'],
      });
    }
    publishedExternal.forEach((m, idx) => {
      if (m.bpb === null) return;
      labelInputs.push({
        id: `ext-pub::${m.model_id}`,
        text: m.model_name,
        x: m.pretrain_flops / xScaleDivisor,
        y: m.bpb,
        priority: 650 - idx,
        preferredPositions: ['top', 'right', 'bottom', 'left', 'topRight', 'bottomRight'],
      });
    });
    estimatedExternal.forEach((m, idx) => {
      if (m.bpb === null) return;
      labelInputs.push({
        id: `ext-est::${m.model_id}`,
        text: m.model_name,
        x: m.pretrain_flops / xScaleDivisor,
        y: m.bpb,
        priority: 600 - idx,
        preferredPositions: ['bottom', 'top', 'left', 'right', 'bottomLeft', 'topLeft'],
      });
    });
    preparedRuns.forEach(({ run, sortedPts }) => {
      const key = seriesIdentity(run);
      if (key === heroKey) return;
      if (!run.is_pareto_frontier) return;
      const bestPt = sortedPts.reduce((acc, p) => (p.bpb < acc.bpb ? p : acc), sortedPts[0]);
      labelInputs.push({
        id: `run::${key}`,
        text: run.run_id,
        x: bestPt.resolvedX / xScaleDivisor,
        y: bestPt.bpb,
        priority: 300 - bestPt.bpb * 10 + (sortedPts.length > 1 ? 20 : 0),
        preferredPositions: ['top', 'right', 'bottom', 'left', 'topRight', 'bottomRight'],
      });
    });

    const placements = computeEditorialLabelPlacements(
      labelInputs,
      {
        xMin: logXAxis.min,
        xMax: logXAxis.max,
        yMin: yBoundsMin,
        yMax: yBoundsMax,
        xLog: true,
        yLog: yAxisMode === 'log',
      },
      allDots,
    );

    const series: Record<string, unknown>[] = [];
    let paretoIdx = 1; // 0 reserved for hero `#93b4ff`
    let candidateIdx = 0;
    let heroSeriesIdx = -1;

    for (const { run, sortedPts } of preparedRuns) {
      const runKey = seriesIdentity(run);
      const isHero = heroKey !== null && runKey === heroKey;
      const bestIdx = sortedPts.reduce(
        (bestI, pt, idx) => (pt.bpb < sortedPts[bestI].bpb ? idx : bestI),
        0,
      );
      const runLabelPlacement = !isHero ? placements.get(`run::${runKey}`) : undefined;

      const pts = sortedPts.map((p, idx) => {
        const displayX = p.resolvedX / xScaleDivisor;
        const isHeroBest = isHero && idx === bestIdx;
        const showPointLabel = !isHero && idx === bestIdx && runLabelPlacement?.show === true;

        return {
          value: [displayX, p.bpb],
          rawX: p.resolvedX,
          runId: run.run_id,
          domain: run.domain ?? data.domain ?? 'overall',
          experimentShortCode: run.experiment_short_code,
          step: p.step,
          tokensSeen: p.tokens_seen,
          wallclock: p.wallclock_gpu_hours,
          ts: p.ts,
          ...(isHeroBest
            ? {
                symbol: 'circle',
                symbolSize: 9,
                itemStyle: {
                  color: PRIME_COLORS.heroBright,
                  borderColor: '#000000',
                  borderWidth: 1.8,
                },
              }
            : {}),
          ...(showPointLabel && runLabelPlacement
            ? {
                label: {
                  show: true,
                  position: runLabelPlacement.position,
                  distance: runLabelPlacement.distance,
                  formatter: run.run_id,
                  color: PRIME_COLORS.textPrimary,
                  backgroundColor: 'rgba(0, 0, 0, 0.72)',
                  padding: [1, 4],
                  borderRadius: 2,
                  fontFamily: PRIME_SANS_FONT,
                  fontSize: 10.5,
                  fontWeight: 500,
                },
              }
            : {}),
        };
      });

      const baseLabel = run.experiment_short_code
        ? `${run.experiment_short_code} · ${run.run_id}`
        : run.run_id;
      const suffixParts: string[] = [];
      if (evalSuiteId === '__all__' && run.eval_suite_id) suffixParts.push(run.eval_suite_id);
      if (domainFilter === '__all__' && run.domain) suffixParts.push(run.domain);
      const label = suffixParts.length > 0 ? `${baseLabel} [${suffixParts.join(' · ')}]` : baseLabel;

      const color = isHero
        ? PRIME_COLORS.hero
        : run.is_pareto_frontier
          ? PARETO_COLORS[paretoIdx++ % PARETO_COLORS.length]
          : CANDIDATE_COLORS[candidateIdx++ % CANDIDATE_COLORS.length];

      const isSinglePt = pts.length === 1;
      const seriesObj: Record<string, unknown> = {
        name: label,
        type: 'line',
        data: pts,
        showSymbol: isSinglePt || pts.length <= 16,
        symbol: 'circle',
        symbolSize: isHero ? (isSinglePt ? 9 : 6) : run.is_pareto_frontier ? 7.5 : 5.5,
        smooth: false,
        lineStyle: {
          color,
          width: isHero ? 2.7 : run.is_pareto_frontier ? 1.9 : 1.15,
          type: run.is_pareto_frontier || isHero ? 'solid' : 'dashed',
          opacity: isHero ? 1 : run.is_pareto_frontier ? 0.88 : 0.42,
          ...(isHero
            ? { shadowBlur: 14, shadowColor: 'rgba(147, 180, 255, 0.34)' }
            : {}),
        },
        itemStyle: isHero
          ? {
              color: PRIME_COLORS.heroBright,
              borderColor: '#000000',
              borderWidth: 1.6,
            }
          : run.is_pareto_frontier
            ? {
                color: isSinglePt ? PRIME_COLORS.white : '#000000',
                borderColor: isSinglePt ? '#000000' : color,
                borderWidth: isSinglePt ? 1 : 2,
              }
            : {
                color: '#000000',
                borderColor: 'rgba(148, 163, 184, 0.52)',
                borderWidth: 1.3,
              },
        emphasis: {
          focus: 'series',
          lineStyle: { width: isHero ? 3.2 : 2.6, opacity: 1 },
          itemStyle: { borderColor: PRIME_COLORS.white, borderWidth: 2 },
        },
        ...(isHero && pts.length >= 2
          ? {
              areaStyle: {
                color: createVerticalCurtainFill('rgba(147, 180, 255, 0.28)', 4),
                origin: 'start',
              },
            }
          : {}),
        z: isHero ? 9 : run.is_pareto_frontier ? 6 : 3,
      };

      if (isHero) {
        heroSeriesIdx = series.length;
      }
      series.push(seriesObj);
    }

    if (xAxis !== 'wallclock') {
      const publishedData = publishedExternal.map((m) => {
        const placement = placements.get(`ext-pub::${m.model_id}`);
        return {
          name: m.model_name,
          value: [m.pretrain_flops / xScaleDivisor, m.bpb],
          rawX: m.pretrain_flops,
          organization: m.organization,
          sourceType: m.flops_source_type,
          relativeFlops: m.relative_flops,
          ...(placement?.show
            ? {
                label: {
                  show: true,
                  position: placement.position,
                  distance: placement.distance,
                  formatter: m.model_name,
                  color: PRIME_COLORS.white,
                  fontFamily: PRIME_SANS_FONT,
                  fontSize: 11.5,
                  fontWeight: 500,
                },
              }
            : { label: { show: false } }),
        };
      });

      if (publishedData.length > 0) {
        series.push({
          name: 'External (published FLOPs)',
          type: 'scatter',
          symbol: 'circle',
          symbolSize: 7.5,
          data: publishedData,
          itemStyle: { color: PRIME_COLORS.white, borderColor: '#000000', borderWidth: 1 },
          z: 10,
        });
      }

      const estimatedData = estimatedExternal.map((m) => {
        const placement = placements.get(`ext-est::${m.model_id}`);
        return {
          name: m.model_name,
          value: [m.pretrain_flops / xScaleDivisor, m.bpb],
          rawX: m.pretrain_flops,
          organization: m.organization,
          sourceType: m.flops_source_type,
          relativeFlops: m.relative_flops,
          ...(placement?.show
            ? {
                label: {
                  show: true,
                  position: placement.position,
                  distance: placement.distance,
                  formatter: m.model_name,
                  color: PRIME_COLORS.textPrimary,
                  fontFamily: PRIME_SANS_FONT,
                  fontSize: 11.5,
                  fontWeight: 500,
                },
              }
            : { label: { show: false } }),
        };
      });

      if (estimatedData.length > 0) {
        series.push({
          name: 'External (estimated FLOPs)',
          type: 'scatter',
          symbol: 'diamond',
          symbolSize: 9.5,
          data: estimatedData,
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.white, borderWidth: 1.7 },
          z: 10,
        });
      }
    }

    const rawAnchorCurve = extractAnchorCurvePoints(activeAnchorForAxis, allRawX);
    if (rawAnchorCurve.length > 0) {
      const anchorCurve = rawAnchorCurve.map(([xVal, yVal]) => [xVal / xScaleDivisor, yVal]);
      series.push({
        name: `Anchor (${activeAnchorForAxis?.version_tag ?? 'active'})`,
        type: 'line',
        data: anchorCurve,
        showSymbol: false,
        smooth: true,
        lineStyle: {
          color: 'rgba(255, 255, 255, 0.34)',
          width: 1.3,
          type: [2, 4],
        },
        itemStyle: { color: 'rgba(255, 255, 255, 0.45)' },
        z: 4,
      });
    }

    // Attach 1-2-5 subtle vertical dotted gridlines, Hero halo + orthogonal drop-lines,
    // and optional custom Iso-Loss crosshair onto the target series (keeping exact series.length).
    const markTargetIdx = heroSeriesIdx >= 0 ? heroSeriesIdx : 0;
    if (series.length > 0) {
      const markLineData: unknown[] = [];

      // Subtle vertical dotted gridlines aligned exactly to our 1-2-5 log ticks
      for (const tickVal of logXAxis.ticks) {
        markLineData.push({
          xAxis: tickVal,
          lineStyle: {
            color: PRIME_COLORS.gridDotted,
            type: [1.5, 4],
            width: 1,
          },
          label: { show: false },
        });
      }

      const heroDisplayX = heroRunInfo ? heroRunInfo.bestX / xScaleDivisor : null;
      const heroMatchesIso =
        heroRunInfo !== null &&
        isoLossBpb !== null &&
        Math.abs(isoLossBpb - heroRunInfo.bestBpb) <= 2e-4;

      // Orthogonal dashed projections from the Hero endpoint straight left to Y and straight down to X
      let markPoint: Record<string, unknown> | undefined;
      if (heroRunInfo && heroSeriesIdx >= 0 && heroDisplayX !== null) {
        const heroPlacement = placements.get(`hero::${seriesIdentity(heroRunInfo.run)}`);

        // Vertical drop-line down to X-axis spine
        markLineData.push([
          {
            coord: [heroDisplayX, yBoundsMin],
            lineStyle: {
              color: PRIME_COLORS.hero,
              type: [4, 4],
              width: 1.2,
              opacity: 0.7,
            },
          },
          { coord: [heroDisplayX, heroRunInfo.bestBpb] },
        ]);

        // Horizontal projection left to Y-axis edge with highlighted Hero BPB readout
        markLineData.push([
          {
            coord: [logXAxis.min, heroRunInfo.bestBpb],
            lineStyle: {
              color: PRIME_COLORS.hero,
              type: [4, 4],
              width: 1.2,
              opacity: 0.72,
            },
            label: {
              show: true,
              position: 'start',
              distance: 8,
              formatter: heroRunInfo.bestBpb.toFixed(4),
              color: PRIME_COLORS.hero,
              backgroundColor: '#000000',
              padding: [1, 4],
              fontFamily: PRIME_MONO_FONT,
              fontSize: 11,
              fontWeight: 600,
            },
          },
          { coord: [heroDisplayX, heroRunInfo.bestBpb] },
        ]);

        markPoint = {
          silent: true,
          animation: false,
          data: [
            {
              coord: [heroDisplayX, heroRunInfo.bestBpb],
              symbol: 'circle',
              symbolSize: 24,
              itemStyle: {
                color: PRIME_COLORS.heroGlow,
                borderColor: PRIME_COLORS.hero,
                borderWidth: 1.7,
              },
              label: {
                show: true,
                position: heroPlacement?.position ?? 'bottom',
                distance: 11,
                formatter: heroRunInfo.run.run_id,
                color: PRIME_COLORS.hero,
                backgroundColor: 'rgba(0, 0, 0, 0.86)',
                padding: [2, 6],
                borderRadius: 3,
                fontFamily: PRIME_SANS_FONT,
                fontSize: 11.5,
                fontWeight: 600,
              },
            },
          ],
        };
      }

      // If user dragged Iso-Loss Crosshair to a custom BPB different from Hero, draw full-width crosshair
      if (isoLossBpb !== null && !heroMatchesIso) {
        markLineData.push({
          yAxis: isoLossBpb,
          lineStyle: {
            color: PRIME_COLORS.hero,
            type: [4, 4],
            width: 1.15,
            opacity: 0.65,
          },
          label: {
            show: true,
            position: 'insideStartTop',
            formatter: `${isoLossBpb.toFixed(4)} BPB`,
            color: PRIME_COLORS.heroBright,
            backgroundColor: 'rgba(0, 0, 0, 0.88)',
            padding: [2, 6],
            fontFamily: PRIME_MONO_FONT,
            fontSize: 10,
          },
        });
      }

      series[markTargetIdx] = {
        ...series[markTargetIdx],
        ...(markPoint ? { markPoint } : {}),
        ...(markLineData.length > 0
          ? {
              markLine: {
                silent: true,
                symbol: 'none',
                animation: false,
                data: markLineData,
              },
            }
          : {}),
      };
    }

    const xCaption =
      useRelativeX && heroRunInfo
        ? `ESTIMATED PRETRAINING FLOPS (RELATIVE TO ${heroRunInfo.run.run_id.toUpperCase()}) · LOG SCALE`
        : `${AXIS_LABELS[xAxis].toUpperCase()} · LOG SCALE`;

    const dataZoom: Record<string, unknown>[] = [
      { type: 'inside', xAxisIndex: 0, filterMode: 'none', start: 0, end: 100 },
      {
        type: 'inside',
        yAxisIndex: 0,
        filterMode: 'none',
        zoomOnMouseWheel: 'shift',
        start: 0,
        end: 100,
      },
    ];
    if (showSliders) {
      dataZoom.push(
        primeDataZoomSlider({ xAxisIndex: 0, bottom: 8, height: 14, start: 0, end: 100 }),
        primeDataZoomSlider({
          yAxisIndex: 0,
          right: 6,
          top: 24,
          bottom: 84,
          width: 11,
          start: 0,
          end: 100,
        }),
      );
    }

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: {
        ...primeTooltipBase('item'),
        formatter: (params: unknown) => {
          const p = params as {
            seriesName?: string;
            value?: number[];
            data?: {
              name?: string;
              rawX?: number;
              domain?: string;
              organization?: string;
              sourceType?: string;
              step?: number;
              tokensSeen?: number;
              relativeFlops?: number | null;
            };
          };
          const val = p.value ?? [];
          const rawXVal = p.data?.rawX ?? val[0];
          const xText = formatXValue(rawXVal, xAxis);
          const relText =
            useRelativeX && typeof val[0] === 'number'
              ? ` (${formatRelativeRatio(val[0])})`
              : '';
          const yText = formatBpb(val[1], 4);
          if (p.data?.organization) {
            return [
              `<strong style="color:#f8fafc">${p.data.name ?? p.seriesName}</strong>`,
              `<span style="color:#9ca3af">${p.data.organization} · ${p.data.sourceType}</span>`,
              `${AXIS_LABELS[xAxis]}: <span style="color:#93b4ff">${xText}${relText}</span>`,
              `BPB: <span style="color:#f8fafc">${yText}</span>`,
              p.data.relativeFlops != null
                ? `Relative FLOPs: <span style="color:#6ee7b7">${formatMultiplier(p.data.relativeFlops)}</span>`
                : '',
            ]
              .filter(Boolean)
              .join('<br/>');
          }
          return [
            `<strong style="color:#f8fafc">${p.seriesName}</strong>`,
            p.data?.domain ? `Domain: <span style="color:#cbd5e1">${p.data.domain}</span>` : '',
            `${AXIS_LABELS[xAxis]}: <span style="color:#93b4ff">${xText}${relText}</span>`,
            `BPB: <span style="color:#f8fafc">${yText}</span>`,
            p.data?.step !== undefined ? `Step: ${p.data.step.toLocaleString()}` : '',
            p.data?.tokensSeen !== undefined ? `Tokens: ${formatSci(p.data.tokensSeen, 2)}` : '',
          ]
            .filter(Boolean)
            .join('<br/>');
        },
      },
      grid: {
        top: 24,
        left: 78,
        right: showSliders ? 38 : 26,
        bottom: showSliders ? 84 : 60,
      },
      dataZoom,
      xAxis: {
        type: 'log',
        min: logXAxis.min,
        max: logXAxis.max,
        name: xCaption,
        nameLocation: 'middle',
        nameGap: 36,
        nameTextStyle: {
          color: PRIME_COLORS.textMuted,
          fontSize: 10,
          fontFamily: PRIME_MONO_FONT,
          letterSpacing: 1.2,
        },
        axisLine: { show: true, lineStyle: { color: PRIME_COLORS.spine, width: 1 } },
        axisTick: {
          show: true,
          length: 6,
          alignWithLabel: true,
          customValues: logXAxis.ticks,
          lineStyle: { color: PRIME_COLORS.spine, width: 1 },
        },
        minorTick: {
          show: true,
          length: 3,
          lineStyle: { color: PRIME_COLORS.spineSubtle },
        },
        splitLine: { show: false },
        axisLabel: {
          customValues: logXAxis.ticks,
          color: (val?: string | number) => {
            if (useRelativeX && typeof val === 'number' && Math.abs(val - 1) < 1e-3) {
              return PRIME_COLORS.hero;
            }
            return PRIME_COLORS.textMuted;
          },
          fontFamily: PRIME_MONO_FONT,
          fontSize: 11,
          margin: 10,
          formatter: (val: number) =>
            useRelativeX
              ? formatRelativeRatio(val)
              : xAxis === 'wallclock'
                ? formatWallclockTick(val)
                : formatCompactFlops(val),
        },
      },
      yAxis: {
        type: yAxisMode === 'log' ? 'log' : 'value',
        scale: true,
        ...(ySpec ? { min: ySpec.min, max: ySpec.max } : {}),
        axisLine: { show: false },
        axisTick: {
          show: true,
          length: 4,
          ...(ySpec ? { customValues: ySpec.ticks } : {}),
          lineStyle: { color: PRIME_COLORS.spine },
        },
        splitLine: {
          show: true,
          lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] },
        },
        axisLabel: {
          ...(ySpec ? { customValues: ySpec.ticks } : {}),
          color: PRIME_COLORS.textMuted,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 11,
          margin: 12,
          formatter: (val: number) => {
            if (
              heroRunInfo &&
              ySpec &&
              Math.abs(val - heroRunInfo.bestBpb) < ySpec.step * 0.38
            ) {
              return '';
            }
            return val.toFixed(ySpec ? Math.max(ySpec.decimals, 3) : 3);
          },
        },
      },
      series,
    };
  }, [
    data,
    filteredSeries,
    activeAnchorForAxis,
    xAxis,
    isoLossBpb,
    evalSuiteId,
    domainFilter,
    bpbStats,
    yAxisMode,
    heroRunInfo,
    useRelativeX,
    xScaleDivisor,
    showSliders,
  ]);

  const sortedWaterfall = useMemo(
    () => (data ? [...data.waterfall].sort((a, b) => a.generation_seq - b.generation_seq) : []),
    [data],
  );

  const activeGenSeq = useMemo(() => {
    if (sortedWaterfall.length === 0) return null;
    if (selectedGenSeq !== null && sortedWaterfall.some((w) => w.generation_seq === selectedGenSeq)) {
      return selectedGenSeq;
    }
    return sortedWaterfall[sortedWaterfall.length - 1].generation_seq;
  }, [sortedWaterfall, selectedGenSeq]);

  const waterfallOption = useMemo<EChartsCoreOption>(() => {
    if (sortedWaterfall.length === 0) return {};
    const labels = sortedWaterfall.map((w) => `G${w.generation_seq}\n${w.label}`);
    const useDualAxis = waterfallScale === 'dual';
    const barAxisIndex = useDualAxis ? 1 : 0;
    const series: Record<string, unknown>[] = [];

    if (waterfallMode === 'both' || waterfallMode === 'flop') {
      series.push(
        {
          name: 'Incremental M_FLOP',
          type: 'bar',
          yAxisIndex: barAxisIndex,
          data: sortedWaterfall.map((w) => w.incremental_m_flop),
          itemStyle: {
            color: 'rgba(147, 180, 255, 0.16)',
            borderColor: 'rgba(147, 180, 255, 0.72)',
            borderWidth: 1,
            borderRadius: [2, 2, 0, 0],
          },
          barMaxWidth: 24,
          barGap: '26%',
          label: {
            show: true,
            position: 'top',
            formatter: (p: { value?: unknown }) =>
              typeof p.value === 'number' ? `${p.value.toFixed(2)}×` : '',
            color: PRIME_COLORS.heroBright,
            fontFamily: PRIME_MONO_FONT,
            fontSize: 10,
          },
        },
        {
          name: 'Cumulative M_FLOP',
          type: 'line',
          yAxisIndex: 0,
          data: sortedWaterfall.map((w) => w.cumulative_m_flop),
          symbol: 'circle',
          symbolSize: 8,
          lineStyle: {
            color: PRIME_COLORS.hero,
            width: 2.4,
            shadowBlur: 10,
            shadowColor: 'rgba(147, 180, 255, 0.25)',
          },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.hero, borderWidth: 2.2 },
          areaStyle: {
            color: createVerticalCurtainFill('rgba(147, 180, 255, 0.18)', 5),
            origin: 'start',
          },
        },
      );
    }

    if (waterfallMode === 'both' || waterfallMode === 'wallclock') {
      series.push(
        {
          name: 'Incremental M_wallclock',
          type: 'bar',
          yAxisIndex: barAxisIndex,
          data: sortedWaterfall.map((w) => w.incremental_m_wallclock),
          itemStyle: {
            color: 'rgba(110, 231, 183, 0.14)',
            borderColor: 'rgba(110, 231, 183, 0.65)',
            borderWidth: 1,
            borderRadius: [2, 2, 0, 0],
          },
          barMaxWidth: 24,
          label: {
            show: true,
            position: 'top',
            formatter: (p: { value?: unknown }) =>
              typeof p.value === 'number' ? `${p.value.toFixed(2)}×` : '',
            color: PRIME_COLORS.emerald,
            fontFamily: PRIME_MONO_FONT,
            fontSize: 10,
          },
        },
        {
          name: 'Cumulative M_wallclock',
          type: 'line',
          yAxisIndex: 0,
          data: sortedWaterfall.map((w) => w.cumulative_m_wallclock),
          symbol: 'circle',
          symbolSize: 7.5,
          lineStyle: { color: PRIME_COLORS.white, width: 2.0, type: [5, 4] },
          itemStyle: { color: '#000000', borderColor: PRIME_COLORS.white, borderWidth: 1.9 },
        },
      );
    }

    const yAxisConfig = useDualAxis
      ? [
          {
            type: 'value',
            name: 'CUMULATIVE (×)',
            nameGap: 16,
            nameTextStyle: {
              color: PRIME_COLORS.textMuted,
              fontSize: 10,
              fontFamily: PRIME_MONO_FONT,
            },
            axisLine: { show: false },
            axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
            splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
            axisLabel: {
              color: PRIME_COLORS.textMuted,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 10,
              formatter: (val: number) => `${val}×`,
            },
          },
          {
            type: 'value',
            name: 'INCREMENTAL (×)',
            nameGap: 16,
            nameTextStyle: {
              color: PRIME_COLORS.hero,
              fontSize: 10,
              fontFamily: PRIME_MONO_FONT,
            },
            axisLine: { show: false },
            axisTick: { show: false },
            splitLine: { show: false },
            axisLabel: {
              color: PRIME_COLORS.hero,
              fontFamily: PRIME_MONO_FONT,
              fontSize: 10,
              formatter: (val: number) => `${val}×`,
            },
          },
        ]
      : {
          type: 'log',
          name: 'MULTIPLIER (×, LOG)',
          nameGap: 16,
          min: 0.8,
          nameTextStyle: {
            color: PRIME_COLORS.textMuted,
            fontSize: 10,
            fontFamily: PRIME_MONO_FONT,
          },
          axisLine: { show: false },
          axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
          splitLine: { lineStyle: { color: PRIME_COLORS.gridDotted, type: [1.5, 4] } },
          axisLabel: {
            color: PRIME_COLORS.textMuted,
            fontFamily: PRIME_MONO_FONT,
            fontSize: 10,
            formatter: (val: number) => `${val}×`,
          },
        };

    return {
      backgroundColor: PRIME_COLORS.stageBg,
      tooltip: primeTooltipBase('axis'),
      legend: {
        top: 2,
        right: 12,
        itemGap: 16,
        textStyle: { color: PRIME_COLORS.textMuted, fontFamily: PRIME_MONO_FONT, fontSize: 10 },
      },
      grid: { top: 50, left: 66, right: useDualAxis ? 66 : 30, bottom: 72 },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { lineStyle: { color: PRIME_COLORS.spine } },
        axisTick: { show: true, length: 4, lineStyle: { color: PRIME_COLORS.spine } },
        axisLabel: {
          color: PRIME_COLORS.textPrimary,
          fontFamily: PRIME_MONO_FONT,
          fontSize: 10,
          interval: 0,
          width: 155,
          overflow: 'break',
          lineHeight: 14,
          margin: 12,
        },
      },
      yAxis: yAxisConfig,
      series,
    };
  }, [sortedWaterfall, waterfallMode, waterfallScale]);

  const isEmpty =
    data !== null &&
    data.internal_series.length === 0 &&
    data.external_models.length === 0;

  const activeDomain = domainFilter || data?.domain || 'overall';
  const showDomainSelector =
    Boolean(data?.available_domains && data.available_domains.length > 1) ||
    Boolean(domainFilter);

  return (
    <div className="space-y-5">
      {/* Header Controls */}
      <div className="telemetry-panel flex flex-wrap items-center justify-between gap-4 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1">
            {(['direct_flops', 'all_in_flops', 'wallclock'] as FrontierXAxis[]).map((axis) => (
              <button
                key={axis}
                type="button"
                onClick={() => setXAxis(axis)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  xAxis === axis
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-500/40'
                    : 'text-slate-400 hover:bg-obsidian-800 hover:text-slate-200'
                }`}
              >
                {AXIS_LABELS[axis]}
              </button>
            ))}
          </div>

          <form
            className="flex flex-wrap items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              setIsoLossBpb(null);
              setDomainFilter('');
              setEvalSuiteId(suiteInput.trim());
            }}
          >
            <Filter className="h-3.5 w-3.5 text-slate-500" />
            {data?.available_eval_suites && data.available_eval_suites.length > 0 ? (
              <select
                value={evalSuiteId || data.eval_suite_id}
                onChange={(e) => {
                  const next = e.target.value;
                  setIsoLossBpb(null);
                  setDomainFilter('');
                  setEvalSuiteId(next);
                  setSuiteInput(next === '__all__' ? '' : next);
                }}
                aria-label="Evaluation suite selector"
                className="telemetry-input font-mono text-xs"
              >
                {data.available_eval_suites.map((suite) => (
                  <option key={suite} value={suite}>
                    {suite}
                  </option>
                ))}
                <option value="__all__">All suites (separate lines)</option>
              </select>
            ) : (
              <>
                <input
                  type="text"
                  value={suiteInput}
                  onChange={(e) => setSuiteInput(e.target.value)}
                  placeholder="eval_suite_id (optional)"
                  aria-label="Evaluation suite ID filter"
                  className="telemetry-input w-48 font-mono text-xs"
                />
                <button type="submit" className="telemetry-btn-secondary">
                  Apply
                </button>
              </>
            )}

            {showDomainSelector && data?.available_domains && (
              <select
                value={domainFilter || data.domain || 'overall'}
                onChange={(e) => {
                  setIsoLossBpb(null);
                  setDomainFilter(e.target.value);
                }}
                aria-label="Evaluation domain selector"
                className="telemetry-input font-mono text-xs"
              >
                {data.available_domains.map((dom) => (
                  <option key={dom} value={dom}>
                    domain: {dom}
                  </option>
                ))}
                <option value="__all__">All domains (separate lines)</option>
              </select>
            )}

            {(evalSuiteId || domainFilter) && (
              <button
                type="button"
                onClick={() => {
                  setIsoLossBpb(null);
                  setSuiteInput('');
                  setEvalSuiteId('');
                  setDomainFilter('');
                }}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                Reset
              </button>
            )}
          </form>

          <button
            type="button"
            aria-pressed={frontierOnly}
            onClick={() => setFrontierOnly((prev) => !prev)}
            className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
              frontierOnly
                ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-200'
                : 'border-slate-800 bg-obsidian-950 text-slate-400 hover:text-slate-200'
            }`}
          >
            {frontierOnly ? 'Frontier Only' : 'All Runs'}
          </button>

          <select
            value={axisFilter}
            onChange={(e) => setAxisFilter(e.target.value)}
            aria-label="Filter frontier by axis"
            className="telemetry-input font-mono text-xs"
          >
            <option value="">All axes</option>
            {availableAxes.map((axis) => (
              <option key={axis} value={axis}>
                {axis}
              </option>
            ))}
          </select>

          <div
            role="group"
            aria-label="Chart click mode"
            className="flex items-center gap-1 rounded-lg border border-slate-800 bg-obsidian-950 p-1"
          >
            <button
              type="button"
              onClick={() => setClickMode('crosshair')}
              className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
                clickMode === 'crosshair'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Crosshair className="h-3 w-3" />
              Crosshair
            </button>
            <button
              type="button"
              onClick={() => setClickMode('inspect')}
              className={`flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
                clickMode === 'inspect'
                  ? 'bg-violet-500/20 text-violet-200'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Search className="h-3 w-3" />
              Inspect Run
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {data?.eval_suite_id && <Badge tone="cyan">suite: {data.eval_suite_id}</Badge>}
          {activeDomain && activeDomain !== '__all__' && (
            <Badge tone="slate">domain: {activeDomain}</Badge>
          )}
          {data?.bootstrap_mode && <Badge tone="amber">bootstrap mode</Badge>}
          {data?.active_anchor ? (
            <Badge tone="emerald">anchor: {data.active_anchor.version_tag}</Badge>
          ) : (
            <Badge tone="slate">no active anchor</Badge>
          )}
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={fetchData} />}

      {loading && !data ? (
        <div className="telemetry-panel flex h-80 items-center justify-center font-mono text-xs text-slate-400">
          Loading frontier telemetry…
        </div>
      ) : isEmpty ? (
        <EmptyState
          icon={<TrendingDown className="h-5 w-5" />}
          title="No Frontier Runs or External Reference Models Yet"
          description="The backend returned 0 internal evaluation trajectories and 0 external reference models for this suite. ReiShI never plots simulated scaling curves—ingest real experiment runs or external model baselines to populate the BPB vs. Compute frontier."
          commandHint="reishi ingest --help&#10;reishi eval-suite list"
        />
      ) : data ? (
        <>
          {/* Main Frontier Chart + Iso-Loss Readout */}
          <div className="grid gap-5 xl:grid-cols-4">
            <div className="prime-chart-stage p-6 xl:col-span-3">
              <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="prime-axis-kicker">LOSS IN BITS PER BYTE ↓</div>
                  <h2 className="mt-1 text-lg font-medium tracking-tight text-white">
                    Uncheatable Scaling Frontier
                  </h2>
                </div>
                <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
                  {xAxis !== 'wallclock' && heroRunInfo && (
                    <button
                      type="button"
                      aria-pressed={relativeFlops}
                      onClick={() => setRelativeFlops((prev) => !prev)}
                      className={`rounded-md border px-2 py-1 text-[10px] transition ${
                        relativeFlops
                          ? 'border-[#93b4ff]/60 bg-[#93b4ff]/15 text-[#c9dbff]'
                          : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/25'
                      }`}
                    >
                      Relative (1×)
                    </button>
                  )}
                  <div
                    role="group"
                    aria-label="Frontier Y-axis scale"
                    className="flex items-center gap-0.5 rounded-md border border-white/10 bg-white/[0.03] p-0.5"
                  >
                    {(
                      [
                        ['auto_tight', 'Focused Y'],
                        ['full', 'Full Y'],
                        ['log', 'Log Y'],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setYAxisMode(mode)}
                        className={`rounded px-2 py-0.5 text-[10px] transition ${
                          yAxisMode === mode
                            ? 'bg-[#93b4ff]/20 text-[#c9dbff]'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowSliders((prev) => !prev)}
                    aria-pressed={showSliders}
                    title="Toggle axis zoom sliders (mouse wheel & drag zoom always active)"
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] transition ${
                      showSliders
                        ? 'border-[#93b4ff]/50 bg-[#93b4ff]/15 text-[#c9dbff]'
                        : 'border-white/10 bg-white/[0.03] text-slate-400 hover:border-white/25 hover:text-slate-200'
                    }`}
                  >
                    <SlidersHorizontal className="h-3 w-3" />
                    Sliders
                  </button>
                  <button
                    type="button"
                    onClick={() => setTallCharts((prev) => !prev)}
                    aria-pressed={tallCharts}
                    className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.03] px-2 py-1 text-[10px] text-slate-300 hover:border-white/25 hover:text-white"
                  >
                    {tallCharts ? (
                      <>
                        <Minimize2 className="h-3 w-3" /> Standard
                      </>
                    ) : (
                      <>
                        <Maximize2 className="h-3 w-3" /> Expand
                      </>
                    )}
                  </button>
                </div>
              </div>

              {/* Prime-style minimal top legend strip */}
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 pb-2 font-mono text-[11px] text-slate-400">
                <div className="flex flex-wrap items-center gap-4">
                  <span className="inline-flex items-center gap-1.5 text-[#c9dbff]">
                    <span className="inline-block h-2 w-2 rounded-full bg-[#93b4ff] ring-2 ring-[#93b4ff]/30" />
                    Hero Pareto
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-slate-200">
                    <span className="inline-block h-2 w-2 rounded-full bg-white" />
                    Pareto Frontier
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-slate-400">
                    <span className="inline-block h-2 w-2 rounded-full border border-slate-500 bg-black" />
                    Candidate ({filteredSeries.length} runs)
                  </span>
                  {data.active_anchor && (
                    <span className="inline-flex items-center gap-1.5 text-slate-400">
                      <span className="inline-block w-3 border-t border-dotted border-white/45" />
                      Anchor
                    </span>
                  )}
                </div>
                {xAxis !== 'wallclock' && data.external_models.length > 0 && (
                  <div className="flex items-center gap-3 text-slate-300">
                    <span className="text-slate-500">Training FLOPs:</span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="inline-block h-2 w-2 rounded-full bg-white" />
                      Published
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="inline-block h-2 w-2 rotate-45 border border-white bg-black" />
                      Estimated
                    </span>
                  </div>
                )}
              </div>

              <EChart
                option={frontierOption}
                height={tallCharts ? 640 : 500}
                ariaLabel={`Frontier chart BPB vs ${AXIS_LABELS[xAxis]}`}
                testId="frontier-chart"
                onPointClick={(params) => {
                  if (clickMode !== 'inspect') return;
                  const payload = params.data as { runId?: string } | undefined;
                  if (payload?.runId) {
                    const matched = data.internal_series.find((r) => r.run_id === payload.runId);
                    if (matched) {
                      void openExperimentInspector(matched);
                    }
                  }
                }}
                onZrClickY={(yVal) => {
                  if (clickMode !== 'crosshair') return;
                  if (bpbRange && yVal >= bpbRange.min && yVal <= bpbRange.max) {
                    setIsoLossBpb(Number(yVal.toFixed(4)));
                  }
                }}
              />

              {/* Prime editorial caption */}
              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
                <p className="prime-editorial-caption">
                  {activeDomain === '__all__' ? 'Multi-domain' : `${activeDomain}`} BPB on{' '}
                  <span className="font-mono text-slate-200">{data.eval_suite_id}</span> across{' '}
                  <span className="text-slate-200">{filteredSeries.length}</span> internal{' '}
                  {filteredSeries.length === 1 ? 'run' : 'runs'}
                  {data.external_models.length > 0 && xAxis !== 'wallclock'
                    ? ` and ${data.external_models.length} external reference models`
                    : ''}
                  {heroRunInfo
                    ? ` · Hero: ${heroRunInfo.run.run_id} (${formatBpb(heroRunInfo.bestBpb, 4)} BPB at ${formatXValue(heroRunInfo.bestX, xAxis)}).`
                    : '.'}
                </p>
                <span className="font-mono text-[10px] text-slate-500">
                  Scroll to zoom · drag to pan
                </span>
              </div>

              {/* Clickable Run Chips */}
              <div className="mt-4 border-t border-white/[0.07] pt-3">
                <div className="mb-2 flex items-center justify-between text-[11px] text-slate-400">
                  <span>Inspect run trajectory &amp; experiment prior-art</span>
                  <span className="font-mono text-[10px] text-slate-500">
                    {filteredSeries.length} shown
                  </span>
                </div>
                {filteredSeries.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    No internal runs match the active frontier / axis filter.
                  </p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {filteredSeries.map((run) => {
                      const chipKey = seriesIdentity(run);
                      const active =
                        inspectedRun !== null && seriesIdentity(inspectedRun) === chipKey;
                      const isHeroChip =
                        heroRunInfo !== null && seriesIdentity(heroRunInfo.run) === chipKey;
                      return (
                        <button
                          key={chipKey}
                          type="button"
                          onClick={() => void openExperimentInspector(run)}
                          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] transition ${
                            active
                              ? 'border-violet-400 bg-violet-500/20 text-violet-100'
                              : isHeroChip
                                ? 'border-[#93b4ff]/60 bg-[#93b4ff]/15 text-[#c9dbff] hover:bg-[#93b4ff]/25'
                                : run.is_pareto_frontier
                                  ? 'border-white/20 bg-white/[0.05] text-slate-100 hover:border-white/35'
                                  : 'border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/25 hover:text-slate-200'
                          }`}
                        >
                          <span>{run.experiment_short_code ?? run.run_id}</span>
                          {run.experiment_short_code && (
                            <span className="text-slate-400">· {run.run_id}</span>
                          )}
                          {domainFilter === '__all__' && run.domain && (
                            <span className="text-[10px] text-slate-500">[{run.domain}]</span>
                          )}
                          {run.is_pareto_frontier && (
                            <span
                              className={`text-[10px] ${isHeroChip ? 'text-[#93b4ff]' : 'text-emerald-300'}`}
                            >
                              ★
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Experiment & Prior-Art Inspector Panel */}
              {inspectedRun && (
                <div
                  data-testid="experiment-inspector"
                  className="mt-4 rounded-xl border border-violet-500/40 bg-obsidian-950/95 p-4"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-xs font-bold text-violet-300">
                          {inspectedExp?.short_code ??
                            inspectedRun.experiment_short_code ??
                            inspectedRun.run_id}
                        </span>
                        {(inspectedExp?.axis ?? inspectedRun.axis) && (
                          <Badge tone="blue">{inspectedExp?.axis ?? inspectedRun.axis}</Badge>
                        )}
                        {inspectedExp && <VerdictBadge verdict={inspectedExp.verdict} />}
                        {inspectedExp && <NoveltyBadge novelty={inspectedExp.novelty_status} />}
                      </div>
                      <h3 className="mt-1 text-sm font-semibold text-slate-100">
                        {inspectedExp?.title ?? inspectedRun.experiment_title ?? inspectedRun.run_id}
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={closeExperimentInspector}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-obsidian-900 px-2.5 py-1 text-xs text-slate-300 hover:border-slate-500 hover:text-slate-100"
                    >
                      <X className="h-3.5 w-3.5" />
                      Close
                    </button>
                  </div>

                  {inspectLoading ? (
                    <p className="mt-3 font-mono text-xs text-slate-400">
                      Loading experiment details…
                    </p>
                  ) : inspectError ? (
                    <div className="mt-3">
                      <ErrorBanner
                        title="Experiment Lookup Failed"
                        message={inspectError}
                        onRetry={() => void openExperimentInspector(inspectedRun)}
                      />
                    </div>
                  ) : inspectedExp ? (
                    <div className="mt-3 space-y-3 text-xs">
                      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">M_FLOP</div>
                          <div className="mt-0.5 text-sm font-semibold text-emerald-300 tabular-nums">
                            {formatMultiplier(inspectedExp.best_m_flop ?? inspectedRun.m_flop)}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">M_wallclock</div>
                          <div className="mt-0.5 text-sm font-semibold text-sky-300 tabular-nums">
                            {formatMultiplier(
                              inspectedExp.best_m_wallclock ?? inspectedRun.m_wallclock,
                            )}
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">Run / Tier</div>
                          <div className="mt-0.5 truncate text-slate-200">
                            {inspectedRun.run_id} ({inspectedRun.tier})
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-obsidian-900/70 p-2.5 font-mono">
                          <div className="text-[10px] text-slate-500">Hardware</div>
                          <div className="mt-0.5 text-slate-200">{inspectedRun.hardware_sku}</div>
                        </div>
                      </div>

                      <div className="rounded-lg border border-slate-800 bg-obsidian-900/60 p-3">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          Hypothesis
                        </div>
                        <p className="mt-1 text-slate-200">{inspectedExp.hypothesis}</p>
                      </div>

                      <div className="rounded-lg border border-slate-800 bg-obsidian-900/60 p-3">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          Diagnosis
                        </div>
                        <p className="mt-1 text-slate-300">
                          {inspectedExp.diagnosis ?? 'No diagnosis recorded yet.'}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-3 space-y-2 text-xs text-slate-400">
                      <p>No experiment short code linked to run {inspectedRun.run_id}.</p>
                      <div className="flex flex-wrap gap-4 font-mono">
                        <span>M_FLOP: {formatMultiplier(inspectedRun.m_flop)}</span>
                        <span>M_wallclock: {formatMultiplier(inspectedRun.m_wallclock)}</span>
                        <span>Hardware: {inspectedRun.hardware_sku}</span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="space-y-4">
              {/* Iso-Loss Crosshair Control & Readout */}
              <div className="telemetry-panel p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
                  <Crosshair className="h-4 w-4" />
                  Iso-Loss Crosshair
                </div>
                {bpbRange ? (
                  <div className="mt-3 space-y-3">
                    <div>
                      <div className="flex items-center justify-between text-[11px] text-slate-400">
                        <label htmlFor="iso-loss-slider">Target BPB</label>
                        <span className="font-mono text-cyan-200 tabular-nums">
                          {isoLossBpb !== null ? isoLossBpb.toFixed(4) : '—'}
                        </span>
                      </div>
                      <input
                        id="iso-loss-slider"
                        type="range"
                        min={bpbRange.min}
                        max={bpbRange.max}
                        step={Math.max((bpbRange.max - bpbRange.min) / 200, 0.0001)}
                        value={isoLossBpb ?? bpbRange.min}
                        onChange={(e) => setIsoLossBpb(Number(e.target.value))}
                        className="mt-1.5 w-full accent-[#93b4ff]"
                      />
                    </div>

                    <div className="space-y-2 rounded-lg border border-slate-800 bg-obsidian-950 p-3 font-mono text-[11px] tabular-nums">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Best Internal</span>
                        <span className="truncate text-slate-100">
                          {isoCrosshair?.bestInternalLabel ?? '—'}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Required X</span>
                        <span className="text-cyan-300">
                          {formatXValue(isoCrosshair?.bestInternalX, xAxis)}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-slate-400">Anchor X</span>
                        <span className="text-slate-200">
                          {formatXValue(isoCrosshair?.anchorX, xAxis)}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2 border-t border-slate-800 pt-2">
                        <span className="text-slate-400">Effective Mult.</span>
                        <span className="text-sm font-semibold text-emerald-300">
                          {formatMultiplier(isoCrosshair?.effectiveMultiplierVsAnchor)}
                        </span>
                      </div>
                    </div>

                    {isoCrosshair?.nearestExternal && (
                      <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3 font-mono text-[11px]">
                        <div className="text-amber-300">Nearest External</div>
                        <div className="mt-1 font-semibold text-slate-100">
                          {isoCrosshair.nearestExternal.modelName}
                        </div>
                        <div className="text-slate-400">
                          {isoCrosshair.nearestExternal.organization} · BPB{' '}
                          {formatBpb(isoCrosshair.nearestExternal.bpb)}
                        </div>
                        <div className="mt-1 text-amber-200">
                          vs Best Internal:{' '}
                          {formatMultiplier(isoCrosshair.nearestExternal.multiplierVsBest)}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No BPB trajectory points available for crosshair interpolation.
                  </p>
                )}
              </div>

              {/* Active Anchor Metadata */}
              <div className="telemetry-panel p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                  <Layers className="h-4 w-4 text-slate-400" />
                  Active Anchor
                </div>
                {data.active_anchor ? (
                  <dl className="mt-3 space-y-1.5 font-mono text-[11px]">
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Tag</dt>
                      <dd className="text-slate-100">{data.active_anchor.version_tag}</dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Promoted From</dt>
                      <dd className="truncate text-cyan-300">
                        {data.active_anchor.promoted_from_run_id ?? '—'}
                      </dd>
                    </div>
                    <div className="flex justify-between gap-2">
                      <dt className="text-slate-500">Created</dt>
                      <dd className="text-slate-300">
                        {formatTimestamp(data.active_anchor.created_at)}
                      </dd>
                    </div>
                    {Object.keys(data.active_anchor.curve_fit_params).length > 0 && (
                      <div className="mt-2 rounded border border-slate-800 bg-obsidian-950 p-2 text-[10px] text-slate-400">
                        {Object.entries(data.active_anchor.curve_fit_params).map(([k, v]) => (
                          <div key={k} className="flex justify-between">
                            <span>{k}</span>
                            <span className="text-slate-200">{formatSci(v, 3)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </dl>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No active frontier anchor promoted yet for this suite and axis.
                  </p>
                )}
              </div>
            </div>
          </div>

          {/* Compounded Multiplier Waterfall — Prime Editorial Forest-Plot + Progression */}
          <div className="prime-chart-stage p-6">
            <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="prime-axis-kicker">COMPOUNDED EFFICIENCY GAINS</div>
                <h2 className="mt-1 text-lg font-medium tracking-tight text-white">
                  Compounded Multiplier Waterfall
                </h2>
                <p className="prime-editorial-caption mt-0.5">
                  Incremental and cumulative M_FLOP &amp; M_wallclock per promoted frontier
                  generation (log-scaled forest strip).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-1">
                  {(
                    [
                      ['dual', 'Dual Axis'],
                      ['log', 'Log Scale'],
                    ] as const
                  ).map(([scale, label]) => (
                    <button
                      key={scale}
                      type="button"
                      onClick={() => setWaterfallScale(scale)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                        waterfallScale === scale
                          ? 'bg-[#93b4ff]/20 text-[#c9dbff]'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="flex items-center gap-1 rounded-lg border border-white/10 bg-white/[0.03] p-1">
                  {(['both', 'flop', 'wallclock'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => setWaterfallMode(m)}
                      className={`rounded px-2.5 py-1 font-mono text-[11px] ${
                        waterfallMode === m
                          ? 'bg-white/15 text-white'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {m === 'both' ? 'Both' : m === 'flop' ? 'M_FLOP' : 'M_wallclock'}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            {sortedWaterfall.length === 0 ? (
              <EmptyState
                title="No Frontier Promotions Recorded"
                description="Compounded multiplier bars appear automatically as candidate runs beat the active frontier anchor and are promoted."
              />
            ) : (
              <div className="space-y-6">
                {/* Prime Log-Scale Forest-Plot Generation Strip (inspired by Prime Intellect) */}
                {(() => {
                  const maxCum = Math.max(
                    ...sortedWaterfall.map((w) =>
                      Math.max(w.cumulative_m_flop, w.cumulative_m_wallclock, 1),
                    ),
                    2,
                  );
                  const logMax = Math.log10(maxCum * 1.15);
                  const toLogPct = (val: number): number => {
                    const clamped = Math.max(1, val);
                    return logMax > 0 ? Math.min(100, (Math.log10(clamped) / logMax) * 100) : 0;
                  };
                  const scaleTicks = [1, 2, 5, 10, 20, 50, 100, 200, 500].filter(
                    (t) => t <= maxCum * 1.15,
                  );
                  return (
                    <div className="overflow-x-auto border-y border-white/[0.08] py-2">
                      {/* Legend row */}
                      <div className="mb-2 flex flex-wrap items-center gap-5 px-2 font-mono text-[11px] text-slate-400">
                        <span className="inline-flex items-center gap-1.5 text-[#c9dbff]">
                          <span className="inline-block h-2 w-2 rounded-full border-2 border-[#93b4ff] bg-black" />
                          Cum. M_FLOP
                        </span>
                        <span className="inline-flex items-center gap-1.5 text-slate-200">
                          <span className="inline-block h-2 w-2 rounded-full border border-white bg-black" />
                          Cum. M_wallclock
                        </span>
                        <span className="inline-flex items-center gap-1.5 text-slate-400">
                          <span className="inline-block h-2 w-4 rounded-sm bg-white/15" />
                          FLOP → Wallclock envelope
                        </span>
                      </div>

                      {/* Column headers + aligned log-scale tick markers */}
                      <div className="grid min-w-[680px] grid-cols-[minmax(240px,2.2fr)_110px_minmax(220px,2.2fr)_88px_94px] items-center gap-3 px-2 py-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-500">
                        <span>Promoted Generation</span>
                        <span>Axis</span>
                        <div className="relative h-4">
                          {scaleTicks.map((t) => (
                            <span
                              key={t}
                              className="absolute top-0 -translate-x-1/2 text-[10px] text-slate-400"
                              style={{ left: `${toLogPct(t)}%` }}
                            >
                              {t}×
                            </span>
                          ))}
                        </div>
                        <span className="text-right">Cum. FLOP</span>
                        <span className="text-right">Cum. Wall</span>
                      </div>

                      <div className="divide-y divide-white/[0.05]">
                        {sortedWaterfall.map((w) => {
                          const isSelected = w.generation_seq === activeGenSeq;
                          const flopPct = toLogPct(w.cumulative_m_flop);
                          const wallPct = toLogPct(w.cumulative_m_wallclock);
                          const lowPct = Math.min(flopPct, wallPct);
                          const spanPct = Math.max(Math.abs(wallPct - flopPct), 0.5);
                          return (
                            <button
                              key={w.generation_seq}
                              type="button"
                              onClick={() => setSelectedGenSeq(w.generation_seq)}
                              className={`grid w-full min-w-[680px] grid-cols-[minmax(240px,2.2fr)_110px_minmax(220px,2.2fr)_88px_94px] items-center gap-3 rounded px-2 py-2.5 text-left text-xs transition ${
                                isSelected ? 'bg-[#93b4ff]/[0.09]' : 'hover:bg-white/[0.03]'
                              }`}
                            >
                              <div className="truncate">
                                <span className="mr-2 font-mono text-[11px] text-slate-500">
                                  G{w.generation_seq}
                                </span>
                                <span
                                  className={
                                    isSelected
                                      ? 'font-medium text-[#c9dbff]'
                                      : 'text-slate-200'
                                  }
                                >
                                  {w.label}
                                </span>
                              </div>
                              <div className="truncate font-mono text-[10px] text-slate-400">
                                {w.axis}
                              </div>
                              <div className="relative flex h-6 items-center">
                                {/* Vertical log-scale hairlines */}
                                {scaleTicks.map((t) => (
                                  <span
                                    key={t}
                                    className="pointer-events-none absolute inset-y-0 w-px bg-white/[0.08]"
                                    style={{ left: `${toLogPct(t)}%` }}
                                  />
                                ))}
                                {/* Subtle control-band pill between FLOP and wallclock multipliers */}
                                <div
                                  className="absolute top-1/2 h-2.5 -translate-y-1/2 rounded-sm bg-white/[0.11]"
                                  style={{ left: `${lowPct}%`, width: `${spanPct}%` }}
                                />
                                {/* Luminous periwinkle stem from 1× to Cum. M_FLOP */}
                                <div
                                  className="absolute left-0 top-1/2 h-[2px] -translate-y-1/2 bg-[#93b4ff]/80"
                                  style={{ width: `${flopPct}%` }}
                                />
                                <span
                                  className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[#93b4ff] bg-black"
                                  style={{ left: `${flopPct}%` }}
                                  title={`Cum. M_FLOP: ${w.cumulative_m_flop.toFixed(2)}×`}
                                />
                                <span
                                  className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-[1.5px] border-white bg-black"
                                  style={{ left: `${wallPct}%` }}
                                  title={`Cum. M_wallclock: ${w.cumulative_m_wallclock.toFixed(2)}×`}
                                />
                              </div>
                              <div className="text-right font-mono text-xs font-semibold text-[#93b4ff] tabular-nums">
                                {w.cumulative_m_flop.toFixed(2)}×
                              </div>
                              <div className="text-right font-mono text-xs font-semibold text-white tabular-nums">
                                {w.cumulative_m_wallclock.toFixed(2)}×
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })()}

                <EChart
                  option={waterfallOption}
                  height={tallCharts ? 440 : 350}
                  ariaLabel="Compounded multiplier waterfall chart"
                  testId="waterfall-chart"
                />
              </div>
            )}
          </div>
        </>
      ) : null}
    </div>
  );
}
