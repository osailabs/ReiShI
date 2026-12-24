import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  ExternalLink,
  FileText,
  Layers,
  Plus,
  Search,
  Sparkles,
  ThumbsDown,
  Zap,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  AcademicPaperRecord,
  ArxivFocusPreset,
  LiteraturePresetItem,
  PaperRecommendationRecord,
} from '../api/types';
import { Badge } from '../components/StatusBadges';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';

interface LiteratureViewProps {
  refreshToken: number;
}

const ARXIV_ID_TOKEN_RE = /^\d{4}\.\d{4,5}(?:v\d+)?$/;

function multiplierTone(score: number): 'emerald' | 'cyan' | 'amber' | 'slate' {
  if (score >= 0.72) return 'emerald';
  if (score >= 0.48) return 'cyan';
  if (score >= 0.25) return 'amber';
  return 'slate';
}

function kindLabel(kind: PaperRecommendationRecord['kind']): {
  label: string;
  tone: 'violet' | 'cyan' | 'emerald';
} {
  if (kind === 'cross_paper_combo') return { label: 'Cross-Paper Mix', tone: 'violet' };
  if (kind === 'paper_x_archive') return { label: 'Paper × Archive', tone: 'emerald' };
  return { label: 'Single Paper', tone: 'cyan' };
}

function priorArtTone(cls: string): 'emerald' | 'amber' | 'rose' {
  if (cls === 'genuinely_novel') return 'emerald';
  if (cls === 'already_done') return 'rose';
  return 'amber';
}

export function LiteratureView({ refreshToken }: LiteratureViewProps) {
  const [presets, setPresets] = useState<LiteraturePresetItem[]>([]);
  const [papers, setPapers] = useState<AcademicPaperRecord[]>([]);
  const [recommendations, setRecommendations] = useState<PaperRecommendationRecord[]>([]);
  const [topHeadroomAxes, setTopHeadroomAxes] = useState<string[]>([]);
  const [saturatedAxes, setSaturatedAxes] = useState<string[]>([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Live arXiv search state
  const [focus, setFocus] = useState<ArxivFocusPreset | ''>('compute_multipliers');
  const [searchQuery, setSearchQuery] = useState('');
  const [includeHfDaily, setIncludeHfDaily] = useState(false);
  const [searching, setSearching] = useState(false);

  // Library filtering & selection for cross-paper synthesis
  const [axisFilter, setAxisFilter] = useState('');
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [expandedPaperId, setExpandedPaperId] = useState<string | null>(null);
  const [fetchingSectionsId, setFetchingSectionsId] = useState<string | null>(null);

  // Synthesis & recommendation actions
  const [synthesisGoal, setSynthesisGoal] = useState('');
  const [combineWithArchive, setCombineWithArchive] = useState(true);
  const [recommending, setRecommending] = useState(false);
  const [synthesizing, setSynthesizing] = useState(false);
  const [mutatingRecId, setMutatingRecId] = useState<string | null>(null);

  const loadAll = useCallback(async (fresh = false) => {
    setError(null);
    try {
      const [presetRes, papersRes, recsRes] = await Promise.all([
        reishiApi.getLiteraturePresets().catch(() => ({ presets: [] })),
        reishiApi.listLiteraturePapers({
          axis: axisFilter || undefined,
          limit: 100,
          fresh,
        }),
        reishiApi.listLiteratureRecommendations({ limit: 50, fresh }),
      ]);
      setPresets(presetRes.presets);
      setPapers(papersRes.papers);
      setRecommendations(recsRes.recommendations);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [axisFilter]);

  useEffect(() => {
    void loadAll(refreshToken > 0);
  }, [loadAll, refreshToken]);

  const handleSearchArxiv = async (e: React.FormEvent) => {
    e.preventDefault();
    setSearching(true);
    setError(null);
    setNotice(null);
    try {
      const tokens = searchQuery
        .split(/[\s,]+/)
        .map((t) => t.trim())
        .filter(Boolean);
      const looksLikeIds =
        tokens.length > 0 && tokens.every((tok) => ARXIV_ID_TOKEN_RE.test(tok));

      const res = await reishiApi.searchLiteraturePapers({
        query: looksLikeIds ? '' : searchQuery.trim(),
        arxiv_ids: looksLikeIds ? tokens : null,
        focus: looksLikeIds ? null : (focus || null),
        include_hf_daily: includeHfDaily,
        max_results: 12,
        sort_by: 'relevance',
        persist: true,
      });
      setNotice(
        `Fetched ${res.fetched_count} papers from ${res.source} (${res.stored_new_count} new, ${res.updated_count} updated).`,
      );
      await loadAll(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSearching(false);
    }
  };

  const handleFetchSections = async (paperId: string) => {
    setFetchingSectionsId(paperId);
    setError(null);
    try {
      const updated = await reishiApi.fetchPaperSections(paperId);
      setPapers((prev) => prev.map((p) => (p.paper_id === updated.paper_id ? updated : p)));
      setExpandedPaperId(updated.paper_id);
      setNotice(
        updated.extracted_sections.length > 0
          ? `Extracted ${updated.extracted_sections.length} ar5iv sections for ${updated.arxiv_id ?? updated.paper_id}.`
          : `No ar5iv HTML sections available yet for ${updated.arxiv_id ?? updated.paper_id}.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setFetchingSectionsId(null);
    }
  };

  const handleRecommend = async () => {
    setRecommending(true);
    setError(null);
    setNotice(null);
    try {
      const batch = await reishiApi.recommendLiteraturePapers({
        goal: synthesisGoal.trim() || searchQuery.trim(),
        focus: focus || 'compute_multipliers',
        target_axis: axisFilter || null,
        include_live_search: papers.length === 0,
        top_k: 8,
        persist: true,
      });
      setTopHeadroomAxes(batch.top_headroom_axes);
      setSaturatedAxes(batch.saturated_axes);
      setNotice(
        `Ranked ${batch.recommendations.length} compute-multiplier recommendations from ${batch.candidate_papers_evaluated} papers.`,
      );
      await loadAll(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRecommending(false);
    }
  };

  const handleSynthesize = async () => {
    setSynthesizing(true);
    setError(null);
    setNotice(null);
    try {
      const batch = await reishiApi.synthesizeLiteratureCombo({
        paper_ids: selectedPaperIds.length > 0 ? selectedPaperIds : null,
        goal: synthesisGoal.trim() || searchQuery.trim(),
        target_axes: axisFilter ? [axisFilter] : null,
        combine_with_archive: combineWithArchive,
        max_combos: 4,
        enqueue_to_inbox: false,
      });
      setTopHeadroomAxes(batch.top_headroom_axes);
      setSaturatedAxes(batch.saturated_axes);
      setNotice(
        `Synthesized ${batch.recommendations.length} cross-paper / archive combo proposal(s).`,
      );
      await loadAll(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSynthesizing(false);
    }
  };

  const handleQueueRec = async (recId: string) => {
    setMutatingRecId(recId);
    setError(null);
    try {
      const updated = await reishiApi.queueLiteratureRecommendation(recId);
      setRecommendations((prev) =>
        prev.map((r) => (r.recommendation_id === updated.recommendation_id ? updated : r)),
      );
      setNotice(`Queued "${updated.title}" into Idea Inbox (${updated.linked_idea_id ?? 'linked'}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutatingRecId(null);
    }
  };

  const handleDismissRec = async (recId: string) => {
    setMutatingRecId(recId);
    setError(null);
    try {
      const updated = await reishiApi.dismissLiteratureRecommendation(recId);
      setRecommendations((prev) =>
        prev.map((r) => (r.recommendation_id === updated.recommendation_id ? updated : r)),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setMutatingRecId(null);
    }
  };

  const togglePaperSelection = (paperId: string) => {
    setSelectedPaperIds((prev) =>
      prev.includes(paperId) ? prev.filter((id) => id !== paperId) : [...prev, paperId],
    );
  };

  return (
    <div className="space-y-5" data-testid="literature-view">
      {/* Top Search & arXiv Sync Panel */}
      <section className="telemetry-panel p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="prime-axis-kicker">ARXIV · HF DAILY PAPERS · COMPUTE MULTIPLIERS</div>
            <p className="mt-1 text-xs text-slate-400">
              Pull ML papers from arXiv, extract FLOP/efficiency signals &amp; ar5iv method sections,
              mix complementary ideas across papers, and export paper-to-outcome trajectories into
              your RSI dataset.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
            <Badge tone="cyan">{papers.length} papers</Badge>
            <Badge tone="violet">{recommendations.length} recs</Badge>
          </div>
        </div>

        <form onSubmit={(e) => void handleSearchArxiv(e)} className="mt-4 space-y-3">
          <div className="grid gap-2.5 md:grid-cols-12">
            <div className="md:col-span-4">
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Compute-Multiplier Preset
              </label>
              <select
                aria-label="arXiv focus preset"
                value={focus}
                onChange={(e) => setFocus(e.target.value as ArxivFocusPreset | '')}
                className="telemetry-input w-full text-xs"
              >
                <option value="">Custom query only</option>
                {presets.length > 0 ? (
                  presets.map((p) => (
                    <option key={p.preset_id} value={p.preset_id}>
                      {p.label}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="compute_multipliers">
                      Compute Multipliers (FLOPs &amp; Sample Efficiency)
                    </option>
                    <option value="optimizers_muon_soap">
                      Optimizers &amp; LR Schedules (Muon / SOAP / WSD)
                    </option>
                    <option value="attention_ssm_mla">
                      Attention, MLA, Linear Attention &amp; Hybrids
                    </option>
                    <option value="fp8_fp4_precision">
                      Low-Precision Training (FP8 / MXFP8 / NVFP4)
                    </option>
                    <option value="gpu_triton_kernels">
                      GPU / Triton / Custom Accelerator Kernels
                    </option>
                    <option value="data_curation_curriculum">
                      Pretraining Data Curation &amp; Curriculum
                    </option>
                  </>
                )}
              </select>
            </div>
            <div className="md:col-span-5">
              <label className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Topic Query or arXiv IDs (e.g. muon fp8 or 2502.12345)
              </label>
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="e.g. gated deltanet, fp4 pretraining, or 2412.06464"
                aria-label="arXiv search query or IDs"
                data-testid="arxiv-search-input"
                className="telemetry-input w-full text-xs"
              />
            </div>
            <div className="flex items-end gap-2 md:col-span-3">
              <button
                type="submit"
                disabled={searching}
                data-testid="arxiv-search-submit"
                className="telemetry-btn-primary w-full justify-center"
              >
                <Search className="h-3.5 w-3.5" />
                {searching ? 'Fetching arXiv…' : 'Search & Save'}
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={includeHfDaily}
                onChange={(e) => setIncludeHfDaily(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-white/20 bg-black"
              />
              Include Hugging Face Daily Papers (community upvotes)
            </label>

            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter papers by axis"
                value={axisFilter}
                onChange={(e) => setAxisFilter(e.target.value)}
                className="telemetry-input py-1 text-xs"
              >
                <option value="">All research axes</option>
                <option value="optimizer_schedule">optimizer_schedule</option>
                <option value="attention">attention</option>
                <option value="architecture">architecture</option>
                <option value="precision_stability">precision_stability</option>
                <option value="kernels">kernels</option>
                <option value="corpus">corpus</option>
                <option value="weight_space">weight_space</option>
                <option value="posttrain_rlvr">posttrain_rlvr</option>
              </select>
            </div>
          </div>
        </form>

        {notice && (
          <div
            data-testid="literature-notice"
            className="mt-3 rounded-lg border border-emerald-400/25 bg-emerald-500/[0.07] px-3 py-2 font-mono text-[11px] text-emerald-200"
          >
            {notice}
          </div>
        )}
        {error && (
          <div className="mt-3">
            <ErrorBanner title="Literature Error" message={error} onRetry={() => void loadAll(true)} />
          </div>
        )}
      </section>

      {/* Main Split Grid: Paper Library (left) + Cross-Paper Recommender (right) */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Paper Library */}
        <section className="telemetry-panel flex flex-col p-5 lg:col-span-6">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] pb-3">
            <div>
              <div className="prime-axis-kicker">INGESTED PAPER LIBRARY</div>
              <p className="mt-0.5 text-[11px] text-slate-400">
                Select 2+ papers to synthesize a custom cross-paper combo, or click Auto-Synthesize.
              </p>
            </div>
            {selectedPaperIds.length > 0 && (
              <button
                type="button"
                onClick={() => setSelectedPaperIds([])}
                className="font-mono text-[11px] text-slate-400 hover:text-white"
              >
                Clear selection ({selectedPaperIds.length})
              </button>
            )}
          </div>

          <div className="mt-3 space-y-3">
            {loading && papers.length === 0 ? (
              <div className="py-10 text-center font-mono text-xs text-slate-500">
                Loading paper library…
              </div>
            ) : papers.length === 0 ? (
              <EmptyState
                title="No papers ingested yet"
                description="Pick a compute-multiplier preset above and click Search & Save to pull academic ML papers directly from arXiv."
              />
            ) : (
              papers.map((paper) => {
                const selected = selectedPaperIds.includes(paper.paper_id);
                const expanded = expandedPaperId === paper.paper_id;
                return (
                  <article
                    key={paper.paper_id}
                    data-testid={`paper-card-${paper.paper_id}`}
                    className={`rounded-xl border p-3.5 transition ${
                      selected
                        ? 'border-violet-400/50 bg-violet-500/[0.08]'
                        : 'border-white/[0.08] bg-black/40 hover:border-white/[0.16]'
                    }`}
                  >
                    <div className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        aria-label={`Select ${paper.title}`}
                        checked={selected}
                        onChange={() => togglePaperSelection(paper.paper_id)}
                        className="mt-1 h-4 w-4 shrink-0 rounded border-white/25 bg-black"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Badge tone={multiplierTone(paper.compute_multiplier_score)}>
                            <Zap className="mr-0.5 inline h-3 w-3" />
                            M-signal {(paper.compute_multiplier_score * 100).toFixed(0)}%
                          </Badge>
                          {paper.arxiv_id && <Badge tone="slate">arXiv:{paper.arxiv_id}</Badge>}
                          {paper.hf_upvotes !== null && paper.hf_upvotes > 0 && (
                            <Badge tone="amber">HF ▲ {paper.hf_upvotes}</Badge>
                          )}
                          {paper.published_at && (
                            <span className="font-mono text-[10px] text-slate-500">
                              {paper.published_at}
                            </span>
                          )}
                        </div>

                        <h3 className="mt-1.5 text-sm font-medium leading-snug text-white">
                          {paper.title}
                        </h3>

                        {paper.authors.length > 0 && (
                          <p className="mt-0.5 truncate text-[11px] text-slate-400">
                            {paper.authors.slice(0, 4).join(', ')}
                            {paper.authors.length > 4 ? ` +${paper.authors.length - 4}` : ''}
                          </p>
                        )}

                        {/* Quantitative claims */}
                        {paper.quantitative_claims.length > 0 && (
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            {paper.quantitative_claims.slice(0, 3).map((claim) => (
                              <span
                                key={claim}
                                className="rounded border border-emerald-400/25 bg-emerald-500/[0.08] px-1.5 py-0.5 font-mono text-[10px] text-emerald-200"
                              >
                                {claim}
                              </span>
                            ))}
                          </div>
                        )}

                        {/* Axes + Mechanisms */}
                        <div className="mt-2 flex flex-wrap gap-1">
                          {paper.axis_tags.slice(0, 3).map((ax) => (
                            <span
                              key={ax}
                              className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                            >
                              {ax}
                            </span>
                          ))}
                          {paper.mechanism_tags.slice(0, 4).map((m) => (
                            <span
                              key={m}
                              className="rounded border border-cyan-400/20 bg-cyan-500/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-cyan-200"
                            >
                              #{m}
                            </span>
                          ))}
                        </div>

                        {/* Actions row */}
                        <div className="mt-2.5 flex flex-wrap items-center gap-3 font-mono text-[11px]">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedPaperId(expanded ? null : paper.paper_id)
                            }
                            className="inline-flex items-center gap-1 text-slate-300 hover:text-white"
                          >
                            <BookOpen className="h-3 w-3" />
                            {expanded ? 'Hide details' : 'Abstract & sections'}
                          </button>
                          {paper.arxiv_id && (
                            <button
                              type="button"
                              disabled={fetchingSectionsId === paper.paper_id}
                              onClick={() => void handleFetchSections(paper.paper_id)}
                              className="inline-flex items-center gap-1 text-cyan-300 hover:text-white disabled:opacity-50"
                            >
                              <FileText className="h-3 w-3" />
                              {fetchingSectionsId === paper.paper_id
                                ? 'Fetching ar5iv…'
                                : paper.extracted_sections.length > 0
                                  ? `${paper.extracted_sections.length} ar5iv sections`
                                  : 'Fetch ar5iv sections'}
                            </button>
                          )}
                          <a
                            href={paper.external_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-slate-400 hover:text-white"
                          >
                            arXiv <ExternalLink className="h-3 w-3" />
                          </a>
                          {paper.pdf_url && (
                            <a
                              href={paper.pdf_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-slate-400 hover:text-white"
                            >
                              PDF <ExternalLink className="h-3 w-3" />
                            </a>
                          )}
                        </div>

                        {expanded && (
                          <div className="mt-3 space-y-2.5 border-t border-white/[0.07] pt-2.5 text-xs text-slate-300">
                            <p className="leading-relaxed">{paper.abstract}</p>
                            {paper.extracted_sections.length > 0 && (
                              <div className="space-y-2">
                                <div className="font-mono text-[10px] uppercase text-cyan-300">
                                  Extracted ar5iv Sections
                                </div>
                                {paper.extracted_sections.map((sec) => (
                                  <div
                                    key={sec.section_title}
                                    className="rounded-lg border border-white/[0.06] bg-black/50 p-2.5"
                                  >
                                    <div className="font-mono text-[11px] font-medium text-white">
                                      {sec.section_title}
                                    </div>
                                    <p className="mt-1 line-clamp-4 text-[11px] leading-relaxed text-slate-400">
                                      {sec.content}
                                    </p>
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </section>

        {/* Recommender & Cross-Paper Synthesis Panel */}
        <section className="telemetry-panel flex flex-col p-5 lg:col-span-6">
          <div className="border-b border-white/[0.07] pb-3">
            <div className="prime-axis-kicker">RECOMMENDATIONS &amp; CROSS-PAPER MIXER</div>
            <p className="mt-0.5 text-[11px] text-slate-400">
              Ranks papers against your live headroom bottlenecks and mixes complementary techniques
              across papers or onto your confirmed frontier experiments.
            </p>

            <div className="mt-3 space-y-2.5">
              <input
                type="text"
                value={synthesisGoal}
                onChange={(e) => setSynthesisGoal(e.target.value)}
                placeholder="Optional goal (e.g. reduce total pretraining FLOPs on Blackwell FP8)"
                aria-label="Synthesis or recommendation goal"
                className="telemetry-input w-full text-xs"
              />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={combineWithArchive}
                    onChange={(e) => setCombineWithArchive(e.target.checked)}
                    className="h-3.5 w-3.5 rounded border-white/20 bg-black"
                  />
                  Also mix with confirmed archive experiments
                </label>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={recommending}
                    onClick={() => void handleRecommend()}
                    data-testid="recommend-papers-btn"
                    className="telemetry-btn-subtle"
                  >
                    <Zap className="h-3.5 w-3.5" />
                    {recommending ? 'Ranking…' : 'Recommend Papers'}
                  </button>
                  <button
                    type="button"
                    disabled={synthesizing || papers.length === 0}
                    onClick={() => void handleSynthesize()}
                    data-testid="synthesize-combo-btn"
                    className="telemetry-btn-primary"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    {synthesizing
                      ? 'Synthesizing…'
                      : selectedPaperIds.length >= 2
                        ? `Mix ${selectedPaperIds.length} Selected`
                        : 'Auto-Mix Cross-Paper'}
                  </button>
                </div>
              </div>
            </div>

            {(topHeadroomAxes.length > 0 || saturatedAxes.length > 0) && (
              <div className="mt-2.5 flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                {topHeadroomAxes.map((ax) => (
                  <Badge key={`hr-${ax}`} tone="emerald">
                    headroom: {ax}
                  </Badge>
                ))}
                {saturatedAxes.map((ax) => (
                  <Badge key={`sat-${ax}`} tone="amber">
                    saturated: {ax}
                  </Badge>
                ))}
              </div>
            )}
          </div>

          <div className="mt-3 space-y-3">
            {recommendations.length === 0 ? (
              <EmptyState
                title="No recommendations generated yet"
                description="Click Recommend Papers or Auto-Mix Cross-Paper to generate archive-grounded, prior-art-checked experiment proposals."
              />
            ) : (
              recommendations.map((rec) => {
                const kMeta = kindLabel(rec.kind);
                const busy = mutatingRecId === rec.recommendation_id;
                return (
                  <article
                    key={rec.recommendation_id}
                    data-testid={`rec-card-${rec.recommendation_id}`}
                    className={`rounded-xl border p-3.5 ${
                      rec.status === 'dismissed'
                        ? 'border-white/[0.05] bg-black/25 opacity-60'
                        : 'border-white/[0.09] bg-black/45'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge tone={kMeta.tone}>
                          <Layers className="mr-0.5 inline h-3 w-3" />
                          {kMeta.label}
                        </Badge>
                        <Badge tone="slate">{rec.target_axis}</Badge>
                        <Badge tone="cyan">{rec.multiplier_mechanism}</Badge>
                        <Badge tone={priorArtTone(rec.prior_art_classification)}>
                          {rec.prior_art_classification.replaceAll('_', ' ')}
                        </Badge>
                      </div>
                      <span className="font-mono text-xs font-semibold text-emerald-300 tabular-nums">
                        score {(rec.overall_score * 100).toFixed(0)}
                      </span>
                    </div>

                    <h3 className="mt-2 text-sm font-medium text-white">{rec.title}</h3>
                    <p className="mt-1 text-xs leading-relaxed text-slate-300">{rec.hypothesis}</p>

                    {rec.synergy_rationale && (
                      <div className="mt-2 rounded-lg border border-violet-400/20 bg-violet-500/[0.06] px-2.5 py-1.5 text-[11px] text-violet-100">
                        <strong className="font-mono text-[10px] uppercase text-violet-300">
                          Synergy:{' '}
                        </strong>
                        {rec.synergy_rationale}
                      </div>
                    )}

                    {rec.expected_multiplier_hint && (
                      <div className="mt-1.5 font-mono text-[10.5px] text-emerald-300">
                        {rec.expected_multiplier_hint}
                      </div>
                    )}

                    {rec.interaction_risks.length > 0 && (
                      <div className="mt-2 flex items-start gap-1.5 text-[11px] text-amber-200/90">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                        <span>{rec.interaction_risks[0]}</span>
                      </div>
                    )}

                    <div className="mt-2 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-slate-400">
                      {rec.source_paper_ids.map((pid) => (
                        <span
                          key={pid}
                          className="rounded bg-white/[0.05] px-1.5 py-0.5 text-slate-300"
                        >
                          {pid}
                        </span>
                      ))}
                      {rec.closest_experiment_short_code && (
                        <span className="text-slate-400">
                          · precedent: {rec.closest_experiment_short_code}
                        </span>
                      )}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2.5">
                      <div className="font-mono text-[10px] text-slate-500 tabular-nums">
                        M {(rec.compute_multiplier_score * 100).toFixed(0)} · HR{' '}
                        {(rec.headroom_alignment_score * 100).toFixed(0)} · Novelty{' '}
                        {(rec.novelty_score * 100).toFixed(0)}
                      </div>
                      <div className="flex items-center gap-2">
                        {rec.status === 'queued' ? (
                          <span className="inline-flex items-center gap-1 font-mono text-[11px] text-emerald-300">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            Queued to Inbox
                          </span>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={busy}
                              onClick={() => void handleQueueRec(rec.recommendation_id)}
                              data-testid={`queue-rec-${rec.recommendation_id}`}
                              className="telemetry-btn-primary py-1 text-xs"
                            >
                              {busy ? <Check className="h-3 w-3" /> : <Plus className="h-3 w-3" />}
                              Queue to Idea Inbox
                            </button>
                            {rec.status !== 'dismissed' && (
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void handleDismissRec(rec.recommendation_id)}
                                className="telemetry-btn-subtle py-1 text-xs"
                                title="Dismiss recommendation (logged as negative preference signal)"
                              >
                                <ThumbsDown className="h-3 w-3" />
                              </button>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  </article>
                );
              })
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
