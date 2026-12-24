import { useCallback, useEffect, useState } from 'react';
import {
  Check,
  Copy,
  Database,
  Download,
  FileArchive,
  FileJson,
  GitCompare,
  Lock,
  MessageSquareCode,
  ShieldAlert,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  X,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  EXPERIMENT_AXES,
  type DatasetExportFormat,
  type DatasetExportSummaryResponse,
} from '../api/types';
import { ErrorBanner } from './ErrorBanner';
import { Badge } from './StatusBadges';

interface DatasetExportModalProps {
  open: boolean;
  onClose: () => void;
}

const FORMAT_CARDS: {
  id: DatasetExportFormat;
  label: string;
  ext: string;
  desc: string;
  icon: typeof FileArchive;
}[] = [
  {
    id: 'zip',
    label: 'Full RSI Bundle',
    ext: '.zip',
    desc: 'Manifest + SHA-256 + all signals, SFT chat, DPO pairs, integrity audit log, MCP traces, incidents & raw telemetry.',
    icon: FileArchive,
  },
  {
    id: 'jsonl',
    label: 'Unified Labelled JSONL',
    ext: '.jsonl',
    desc: 'Every positive, negative, incident, anomaly & raw record with polarity + reward score.',
    icon: FileJson,
  },
  {
    id: 'sft',
    label: 'SFT Instruction Chat',
    ext: '.jsonl',
    desc: 'System/User/Assistant trajectories ready for TRL, Axolotl, or Prime RL fine-tuning.',
    icon: MessageSquareCode,
  },
  {
    id: 'dpo',
    label: 'DPO Preference Pairs',
    ext: '.jsonl',
    desc: 'Contrastive chosen vs. rejected research outcomes, DAG refinements & incident fixes.',
    icon: GitCompare,
  },
];

export function DatasetExportModal({ open, onClose }: DatasetExportModalProps) {
  const [format, setFormat] = useState<DatasetExportFormat>('zip');
  const [includePositive, setIncludePositive] = useState(true);
  const [includeNegative, setIncludeNegative] = useState(true);
  const [includeNeutral, setIncludeNeutral] = useState(true);
  const [includeRaw, setIncludeRaw] = useState(true);
  const [axis, setAxis] = useState('');

  const [summary, setSummary] = useState<DatasetExportSummaryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [downloading, setDownloading] = useState(false);
  const [receipt, setReceipt] = useState<{
    filename: string;
    recordCount: number;
    pairCount: number;
    sha256: string | null;
  } | null>(null);
  const [copiedCmd, setCopiedCmd] = useState(false);

  const fetchSummary = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await reishiApi.getExportSummary({
        includePositive,
        includeNegative,
        includeNeutral,
        includeRaw,
        axis: axis || undefined,
      });
      setSummary(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [includePositive, includeNegative, includeNeutral, includeRaw, axis]);

  useEffect(() => {
    if (!open) return;
    void fetchSummary();
  }, [open, fetchSummary]);

  if (!open) return null;

  const totalPolarity =
    (summary?.positive_signals ?? 0) +
    (summary?.negative_signals ?? 0) +
    (summary?.neutral_signals ?? 0);
  const posPct = totalPolarity > 0 ? ((summary?.positive_signals ?? 0) / totalPolarity) * 100 : 0;
  const negPct = totalPolarity > 0 ? ((summary?.negative_signals ?? 0) / totalPolarity) * 100 : 0;
  const neuPct = Math.max(0, 100 - posPct - negPct);

  const cliSnippet = `reishi export-dataset --format ${format}${
    axis ? ` --axis ${axis}` : ''
  }${!includeRaw ? ' --no-raw' : ''} -o reishi_rsi_dataset.${format === 'zip' ? 'zip' : 'jsonl'}`;

  const handleDownload = async () => {
    setDownloading(true);
    setError(null);
    setReceipt(null);
    try {
      const res = await reishiApi.downloadDataset({
        format,
        includePositive,
        includeNegative,
        includeNeutral,
        includeRaw,
        axis: axis || undefined,
      });
      const url = URL.createObjectURL(res.blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = res.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      setReceipt({
        filename: res.filename,
        recordCount: res.recordCount,
        pairCount: res.pairCount,
        sha256: res.sha256,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloading(false);
    }
  };

  const handleCopyCli = async () => {
    try {
      await navigator.clipboard.writeText(cliSnippet);
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1800);
    } catch {
      // clipboard API may be unavailable in test environments
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Export Labelled RSI Training Dataset"
      data-testid="dataset-export-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md"
    >
      <div className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#080a0e] shadow-2xl shadow-black">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] px-6 py-4">
          <div>
            <div className="prime-axis-kicker">RSI FEEDBACK FLYWHEEL · TRAINABLE EXPORT</div>
            <h2 className="mt-1 text-base font-medium tracking-tight text-white">
              Export Labelled ReiShI Dataset
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Exports all positive outcomes, negative failures, incidents, anomalies, preference pairs, and raw telemetry.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close dataset export dialog"
            className="rounded-lg border border-white/10 p-1.5 text-slate-400 transition hover:border-white/20 hover:bg-white/[0.06] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 space-y-5 overflow-y-auto px-6 py-5">
          {/* Hard isolation guarantee */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-500/20 bg-emerald-500/[0.05] px-3.5 py-2.5 text-xs">
            <div className="flex items-center gap-2 text-emerald-300">
              <Lock className="h-3.5 w-3.5 shrink-0" />
              <span className="font-medium">Hard Anti-Gaming Isolation Active</span>
              <span className="text-slate-400">
                — <code className="font-mono text-[11px] text-emerald-200">sealed_audit.*</code> is strictly excluded.
              </span>
            </div>
            {summary && (
              <Badge tone="slate">{summary.export_schema_version}</Badge>
            )}
          </div>

          {error && <ErrorBanner title="Export Error" message={error} onRetry={fetchSummary} />}

          {/* Live Signal Composition */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="prime-axis-kicker">LIVE SIGNAL INVENTORY</span>
              {loading && (
                <span className="font-mono text-[11px] text-slate-500">Scanning archive…</span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1 font-mono text-[10px] uppercase text-emerald-400/90">
                  <ThumbsUp className="h-3 w-3" />
                  Positive
                </div>
                <div
                  data-testid="export-positive-count"
                  className="mt-1 font-mono text-lg font-semibold text-white tabular-nums"
                >
                  {summary ? summary.positive_signals.toLocaleString() : '—'}
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1 font-mono text-[10px] uppercase text-rose-400/90">
                  <ThumbsDown className="h-3 w-3" />
                  Negative
                </div>
                <div
                  data-testid="export-negative-count"
                  className="mt-1 font-mono text-lg font-semibold text-white tabular-nums"
                >
                  {summary ? summary.negative_signals.toLocaleString() : '—'}
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1 font-mono text-[10px] uppercase text-[#93b4ff]">
                  <GitCompare className="h-3 w-3" />
                  DPO Pairs
                </div>
                <div
                  data-testid="export-dpo-count"
                  className="mt-1 font-mono text-lg font-semibold text-white tabular-nums"
                >
                  {summary ? summary.preference_pairs.toLocaleString() : '—'}
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1 font-mono text-[10px] uppercase text-amber-400/90">
                  <ShieldAlert className="h-3 w-3" />
                  Incidents
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
                  {summary
                    ? (summary.incidents_count + summary.anomalies_count + summary.error_events_count).toLocaleString()
                    : '—'}
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1 font-mono text-[10px] uppercase text-slate-400">
                  <Database className="h-3 w-3" />
                  Raw Rows
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
                  {summary ? summary.raw_telemetry_rows.toLocaleString() : '—'}
                </div>
              </div>
            </div>

            {/* Polarity distribution bar */}
            {summary && totalPolarity > 0 && (
              <div className="space-y-1.5">
                <div className="flex h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                  {posPct > 0 && (
                    <div
                      style={{ width: `${posPct}%` }}
                      className="bg-emerald-400/80 transition-all"
                      title={`Positive: ${summary.positive_signals}`}
                    />
                  )}
                  {negPct > 0 && (
                    <div
                      style={{ width: `${negPct}%` }}
                      className="bg-rose-400/80 transition-all"
                      title={`Negative: ${summary.negative_signals}`}
                    />
                  )}
                  {neuPct > 0 && (
                    <div
                      style={{ width: `${neuPct}%` }}
                      className="bg-[#93b4ff]/50 transition-all"
                      title={`Neutral / Raw: ${summary.neutral_signals}`}
                    />
                  )}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-slate-400 tabular-nums">
                  <span>
                    Total exportable records:{' '}
                    <strong className="text-slate-100">{summary.total_records.toLocaleString()}</strong>
                  </span>
                  <span>
                    {summary.experiments_count} exp · {summary.runs_count} runs · {summary.journal_entries_count} journal · {summary.skeptic_reviews_count} skeptic · {summary.integrity_events_count ?? 0} integrity · {summary.mcp_tool_traces_count ?? 0} mcp traces · {summary.academic_papers_count ?? 0} papers · {summary.paper_recommendations_count ?? 0} recs · {summary.harness_branches_count ?? 0} harness branches
                  </span>
                </div>
              </div>
            )}

            {/* Breakdown chips */}
            {summary && Object.keys(summary.counts_by_record_type).length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(summary.counts_by_record_type).map(([kind, count]) => (
                  <span
                    key={kind}
                    className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-black/70 px-2 py-0.5 font-mono text-[10px] text-slate-300 tabular-nums"
                  >
                    <span className="text-slate-400">{kind}</span>
                    <strong className="text-white">{count.toLocaleString()}</strong>
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Format Selection */}
          <div className="space-y-2.5">
            <div className="prime-axis-kicker">EXPORT FORMAT</div>
            <div className="grid gap-2.5 sm:grid-cols-2">
              {FORMAT_CARDS.map((card) => {
                const Icon = card.icon;
                const active = format === card.id;
                return (
                  <button
                    key={card.id}
                    type="button"
                    onClick={() => setFormat(card.id)}
                    className={`flex flex-col rounded-xl border p-3.5 text-left transition ${
                      active
                        ? 'border-[#93b4ff]/60 bg-[#93b4ff]/[0.08]'
                        : 'border-white/[0.08] bg-black/50 hover:border-white/20 hover:bg-white/[0.02]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2 text-xs font-semibold text-white">
                        <Icon className={`h-3.5 w-3.5 ${active ? 'text-[#93b4ff]' : 'text-slate-400'}`} />
                        {card.label}
                      </div>
                      <span className="font-mono text-[10px] text-slate-400">{card.ext}</span>
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">{card.desc}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Signal Filters */}
          <div className="rounded-xl border border-white/[0.08] bg-black/40 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="prime-axis-kicker">SIGNAL CHANNELS &amp; AXIS FILTER</span>
              <select
                value={axis}
                onChange={(e) => setAxis(e.target.value)}
                aria-label="Filter export by axis"
                className="telemetry-input font-mono text-[11px]"
              >
                <option value="">All research axes</option>
                {EXPERIMENT_AXES.map((ax) => (
                  <option key={ax} value={ax}>
                    {ax}
                  </option>
                ))}
              </select>
            </div>
            <div className="grid gap-2.5 sm:grid-cols-2">
              <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs text-slate-200">
                <input
                  type="checkbox"
                  checked={includePositive}
                  onChange={(e) => setIncludePositive(e.target.checked)}
                  className="accent-[#93b4ff]"
                />
                <span>Positive Signals (Pareto, confirmed, fixes)</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs text-slate-200">
                <input
                  type="checkbox"
                  checked={includeNegative}
                  onChange={(e) => setIncludeNegative(e.target.checked)}
                  className="accent-[#93b4ff]"
                />
                <span>Negative Signals (incidents, anomalies, fails)</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs text-slate-200">
                <input
                  type="checkbox"
                  checked={includeNeutral}
                  onChange={(e) => setIncludeNeutral(e.target.checked)}
                  className="accent-[#93b4ff]"
                />
                <span>Operator Journal, Threads &amp; Literature</span>
              </label>
              <label className="flex cursor-pointer items-center gap-2.5 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs text-slate-200">
                <input
                  type="checkbox"
                  checked={includeRaw}
                  onChange={(e) => setIncludeRaw(e.target.checked)}
                  className="accent-[#93b4ff]"
                />
                <span>Raw Parquet Telemetry Rows</span>
              </label>
            </div>
          </div>

          {/* Automation Snippet */}
          <div className="rounded-xl border border-white/[0.08] bg-black px-3.5 py-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-[10px] uppercase tracking-wider text-slate-500">
                RSI / CI Automation Command
              </span>
              <button
                type="button"
                onClick={handleCopyCli}
                className="inline-flex items-center gap-1 font-mono text-[10px] text-[#93b4ff] hover:text-white"
              >
                {copiedCmd ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                {copiedCmd ? 'Copied' : 'Copy'}
              </button>
            </div>
            <pre className="mt-1 overflow-x-auto font-mono text-[11px] text-slate-200">
              {cliSnippet}
            </pre>
          </div>

          {receipt && (
            <div
              data-testid="export-download-receipt"
              className="rounded-xl border border-emerald-500/30 bg-emerald-500/[0.07] px-4 py-3 text-xs text-emerald-200"
            >
              <div className="flex items-center gap-2 font-semibold text-emerald-100">
                <Sparkles className="h-3.5 w-3.5 text-emerald-300" />
                Downloaded {receipt.filename}
              </div>
              <div className="mt-1 font-mono text-[11px] text-emerald-300/90 tabular-nums">
                {receipt.recordCount.toLocaleString()} records · {receipt.pairCount.toLocaleString()} DPO pairs
                {receipt.sha256 ? ` · sha256:${receipt.sha256.slice(0, 16)}…` : ''}
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] bg-[#06070a] px-6 py-3.5">
          <div className="font-mono text-[11px] text-slate-400">
            MCP tool: <code className="text-slate-200">export_rsi_dataset</code>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" onClick={onClose} className="telemetry-btn-secondary">
              Close
            </button>
            <button
              type="button"
              onClick={handleDownload}
              disabled={downloading}
              data-testid="export-download-btn"
              className="telemetry-btn-primary"
            >
              <Download className="h-3.5 w-3.5" />
              {downloading ? 'Building Dataset…' : 'Download Trainable Dataset'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
