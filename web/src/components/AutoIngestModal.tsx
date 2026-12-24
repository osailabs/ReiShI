import { useCallback, useEffect, useState, type DragEvent } from 'react';
import {
  CheckCircle2,
  CloudDownload,
  FileCode2,
  FolderSearch,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import {
  EXPERIMENT_AXES,
  type AutoIngestResponse,
  type AutoIngestStatusResponse,
  type IngestFilePayload,
} from '../api/types';
import { ErrorBanner } from './ErrorBanner';
import { Badge } from './StatusBadges';

interface AutoIngestModalProps {
  open: boolean;
  onClose: () => void;
  onIngested: () => void;
}

type IngestTab = 'upload' | 'scan';

export function AutoIngestModal({ open, onClose, onIngested }: AutoIngestModalProps) {
  const [tab, setTab] = useState<IngestTab>('upload');
  const [statusInfo, setStatusInfo] = useState<AutoIngestStatusResponse | null>(null);

  // Upload / paste state
  const [queuedFiles, setQueuedFiles] = useState<IngestFilePayload[]>([]);
  const [pasteFilename, setPasteFilename] = useState('train.log');
  const [pasteContent, setPasteContent] = useState('');
  const [runIdOverride, setRunIdOverride] = useState('');
  const [evalSuiteOverride, setEvalSuiteOverride] = useState('');
  const [axisOverride, setAxisOverride] = useState('');
  const [autoIncidents, setAutoIncidents] = useState(true);
  const [dryRun, setDryRun] = useState(false);
  const [dragging, setDragging] = useState(false);

  // Scan path & S3 sync state
  const [scanPath, setScanPath] = useState('');
  const [recursive, setRecursive] = useState(true);
  const [forceScan, setForceScan] = useState(false);
  const [s3Prefix, setS3Prefix] = useState('runs/');
  const [syncErrorEvents, setSyncErrorEvents] = useState(true);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AutoIngestResponse | null>(null);

  const fetchStatus = useCallback(async () => {
    try {
      const res = await reishiApi.getIngestStatus();
      setStatusInfo(res);
    } catch {
      // Non-fatal if status endpoint unavailable in unit mocks
    }
  }, []);

  useEffect(() => {
    if (!open) return;
    void fetchStatus();
  }, [open, fetchStatus]);

  if (!open) return null;

  const readBrowserFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const loaded: IngestFilePayload[] = [];
    for (const file of Array.from(fileList)) {
      const text = await file.text();
      loaded.push({ filename: file.name, content: text, format: 'auto' });
    }
    setQueuedFiles((prev) => [...prev, ...loaded]);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    void readBrowserFiles(e.dataTransfer.files);
  };

  const handleRunUpload = async () => {
    const files: IngestFilePayload[] = [...queuedFiles];
    if (pasteContent.trim()) {
      files.push({
        filename: pasteFilename.trim() || 'pasted.log',
        content: pasteContent,
        format: 'auto',
      });
    }
    if (files.length === 0) {
      setError('Drop at least one file or paste raw log/JSON/YAML/TOML/CSV content first.');
      return;
    }

    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const res = await reishiApi.uploadIngestArtifacts({
        files,
        run_id: runIdOverride.trim() || undefined,
        eval_suite_id: evalSuiteOverride.trim() || undefined,
        axis: axisOverride || undefined,
        dry_run: dryRun,
        auto_create_incidents: autoIncidents,
      });
      setResult(res);
      if (!res.dry_run) {
        onIngested();
        void fetchStatus();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleRunScan = async () => {
    if (!scanPath.trim()) {
      setError('Enter a local file or directory path to scan.');
      return;
    }
    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const res = await reishiApi.scanIngestPath({
        path: scanPath.trim(),
        recursive,
        dry_run: dryRun,
        force: forceScan,
        eval_suite_id: evalSuiteOverride.trim() || undefined,
        axis: axisOverride || undefined,
      });
      setResult(res);
      if (!res.dry_run && res.files_processed > 0) {
        onIngested();
        void fetchStatus();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleRunS3Sync = async () => {
    setSubmitting(true);
    setError(null);
    setResult(null);
    try {
      const res = await reishiApi.scanIngestS3({
        prefix: s3Prefix.trim() || 'runs/',
        dry_run: dryRun,
        force: forceScan,
        sync_error_events: syncErrorEvents,
      });
      setResult(res);
      if (!res.dry_run && (res.files_processed > 0 || res.incidents_created_or_linked > 0)) {
        onIngested();
        void fetchStatus();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Universal Auto-Ingest"
      data-testid="auto-ingest-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md"
    >
      <div className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#080a0e] shadow-2xl shadow-black">
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] px-6 py-4">
          <div>
            <div className="prime-axis-kicker">AUTOMATED TELEMETRY &amp; SIGNAL INGESTION</div>
            <h2 className="mt-1 text-base font-medium tracking-tight text-white">
              Auto-Populate Graphs from Logs, JSON, YAML, TOML &amp; CSV
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              Extracts step metrics, BPB vs. FLOPs evals, resource profiles, NaN/spike anomalies, and crash incidents automatically.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close auto-ingest dialog"
            className="rounded-lg border border-white/10 p-1.5 text-slate-400 transition hover:border-white/20 hover:bg-white/[0.06] hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Mode Switcher */}
        <div className="flex items-center gap-2 border-b border-white/[0.06] bg-[#06070a] px-6 py-2.5">
          <button
            type="button"
            onClick={() => setTab('upload')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              tab === 'upload'
                ? 'bg-[#93b4ff]/15 text-[#b4ccff] ring-1 ring-[#93b4ff]/40'
                : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
            }`}
          >
            <Upload className="h-3.5 w-3.5" />
            Drop Files / Paste Raw
          </button>
          <button
            type="button"
            onClick={() => setTab('scan')}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              tab === 'scan'
                ? 'bg-[#93b4ff]/15 text-[#b4ccff] ring-1 ring-[#93b4ff]/40'
                : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
            }`}
          >
            <FolderSearch className="h-3.5 w-3.5" />
            Scan Directory / Watch
          </button>
          {statusInfo && (
            <span className="ml-auto font-mono text-[10px] text-slate-500">
              tracked files: {statusInfo.tracked_files_count}
            </span>
          )}
        </div>

        {/* Body */}
        <div className="flex-1 space-y-4 overflow-y-auto px-6 py-5">
          {error && <ErrorBanner title="Auto-Ingest Error" message={error} />}

          {tab === 'upload' ? (
            <>
              {/* Dropzone */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
                className={`flex flex-col items-center justify-center rounded-xl border border-dashed px-6 py-6 text-center transition ${
                  dragging
                    ? 'border-[#93b4ff] bg-[#93b4ff]/10'
                    : 'border-white/15 bg-black/50 hover:border-white/25'
                }`}
              >
                <FileCode2 className="mb-2 h-6 w-6 text-[#93b4ff]" />
                <div className="text-xs font-medium text-slate-100">
                  Drag &amp; drop training logs or structured files here
                </div>
                <div className="mt-1 font-mono text-[10px] text-slate-400">
                  .log · .txt · .json · .jsonl · .yaml · .yml · .toml · .csv · .tsv
                </div>
                <label className="telemetry-btn-secondary mt-3 cursor-pointer">
                  <Upload className="h-3.5 w-3.5" />
                  Browse Files
                  <input
                    type="file"
                    multiple
                    accept=".log,.txt,.json,.jsonl,.ndjson,.yaml,.yml,.toml,.csv,.tsv"
                    className="hidden"
                    onChange={(e) => void readBrowserFiles(e.target.files)}
                  />
                </label>
              </div>

              {queuedFiles.length > 0 && (
                <div className="space-y-1.5">
                  <div className="prime-axis-kicker">QUEUED FILES ({queuedFiles.length})</div>
                  <div className="flex flex-wrap gap-2">
                    {queuedFiles.map((f, i) => (
                      <span
                        key={`${f.filename}-${i}`}
                        className="inline-flex items-center gap-2 rounded-lg border border-white/10 bg-white/[0.03] px-2.5 py-1 font-mono text-[11px] text-slate-200"
                      >
                        {f.filename}
                        <span className="text-slate-500">
                          ({Math.max(1, Math.round(f.content.length / 1024))} KB)
                        </span>
                        <button
                          type="button"
                          onClick={() =>
                            setQueuedFiles((prev) => prev.filter((_, idx) => idx !== i))
                          }
                          aria-label={`Remove ${f.filename}`}
                          className="text-slate-500 hover:text-rose-300"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {/* Direct Paste Area */}
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="ingest-paste-content"
                    className="prime-axis-kicker"
                  >
                    OR PASTE RAW LOG / JSON / YAML / TOML
                  </label>
                  <input
                    type="text"
                    value={pasteFilename}
                    onChange={(e) => setPasteFilename(e.target.value)}
                    aria-label="Artifact filename"
                    placeholder="train.log"
                    className="telemetry-input w-40 font-mono text-[11px]"
                  />
                </div>
                <textarea
                  id="ingest-paste-content"
                  rows={5}
                  value={pasteContent}
                  onChange={(e) => setPasteContent(e.target.value)}
                  placeholder={
                    'step=100 loss=2.14 val_bpb=1.08 lr=3e-4 grad_norm=0.42 tokens=1.2M flops=3.6e14 mfu=41%\nstep=200 loss=1.91 val_bpb=0.98 lr=3e-4 grad_norm=0.39 tokens=2.4M flops=7.2e14 mfu=43%'
                  }
                  className="telemetry-input w-full font-mono text-[11px]"
                />
              </div>
            </>
          ) : (
            <div className="space-y-4">
              {/* Remote S3 / RustFS Run Log Auto-Sync */}
              <div className="rounded-xl border border-[#93b4ff]/20 bg-[#93b4ff]/[0.04] p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="prime-axis-kicker text-[#b4ccff]">REMOTE S3 / RUSTFS RUN LOGS</div>
                    <p className="mt-1 text-xs text-slate-300">
                      Parse uploaded training logs (<code className="font-mono text-slate-100">*.log</code>,{' '}
                      <code className="font-mono text-slate-100">train_metrics.jsonl</code>,{' '}
                      <code className="font-mono text-slate-100">*_report.json</code>) from remote object storage and auto-log errors &amp; warnings into Incidents.
                    </p>
                    {statusInfo?.s3_artifacts_uri && (
                      <div className="mt-1.5 font-mono text-[10px] text-slate-400">
                        bucket: <span className="text-slate-200">{statusInfo.s3_artifacts_uri}</span>
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    disabled={submitting}
                    onClick={handleRunS3Sync}
                    data-testid="auto-ingest-s3-sync-btn"
                    className="telemetry-btn-primary shrink-0"
                  >
                    <CloudDownload className="h-3.5 w-3.5" />
                    {submitting ? 'Syncing…' : dryRun ? 'Preview S3 Sync' : 'Sync S3 Run Logs'}
                  </button>
                </div>
                <div className="mt-3 flex flex-wrap items-center gap-3">
                  <div className="flex items-center gap-2">
                    <label htmlFor="ingest-s3-prefix" className="font-mono text-[10px] uppercase text-slate-400">
                      Prefix
                    </label>
                    <input
                      id="ingest-s3-prefix"
                      type="text"
                      value={s3Prefix}
                      onChange={(e) => setS3Prefix(e.target.value)}
                      className="telemetry-input w-36 font-mono text-[11px]"
                    />
                  </div>
                  <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                    <input
                      type="checkbox"
                      checked={syncErrorEvents}
                      onChange={(e) => setSyncErrorEvents(e.target.checked)}
                      className="accent-[#93b4ff]"
                    />
                    Promote unlinked error_events to Incidents
                  </label>
                </div>
              </div>

              <div>
                <label
                  htmlFor="ingest-scan-path"
                  className="mb-1.5 block prime-axis-kicker"
                >
                  LOCAL DIRECTORY OR FILE PATH
                </label>
                <input
                  id="ingest-scan-path"
                  type="text"
                  value={scanPath}
                  onChange={(e) => setScanPath(e.target.value)}
                  placeholder="e.g. Z:/model1-recipe/runs or ./logs"
                  className="telemetry-input w-full font-mono text-xs"
                />
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={recursive}
                    onChange={(e) => setRecursive(e.target.checked)}
                    className="accent-[#93b4ff]"
                  />
                  Recursive directory scan
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={forceScan}
                    onChange={(e) => setForceScan(e.target.checked)}
                    className="accent-[#93b4ff]"
                  />
                  Force re-ingest unchanged files
                </label>
              </div>

              <div className="rounded-xl border border-white/[0.08] bg-black px-4 py-3 text-xs">
                <div className="prime-axis-kicker">HEADLESS WATCHER AUTOMATION</div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Run the watcher continuously or declare <code className="font-mono text-slate-200">[auto_ingest] watch_dirs</code> in{' '}
                  <code className="font-mono text-slate-200">config/reishi.toml</code> for automatic daemon ingestion:
                </p>
                <pre className="mt-2 overflow-x-auto font-mono text-[11px] text-[#b4ccff]">
                  {`reishi auto-ingest ${scanPath.trim() || './runs'} --watch --interval 10`}
                </pre>
                {statusInfo && statusInfo.watch_dirs.length > 0 && (
                  <div className="mt-2 flex flex-wrap items-center gap-1.5">
                    <span className="font-mono text-[10px] text-slate-500">watch_dirs:</span>
                    {statusInfo.watch_dirs.map((d) => (
                      <Badge key={d} tone="cyan">
                        {d}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Optional Metadata Overrides */}
          <div className="grid gap-3 rounded-xl border border-white/[0.08] bg-black/40 p-3.5 sm:grid-cols-3">
            {tab === 'upload' && (
              <div>
                <label htmlFor="ingest-run-id" className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                  Run ID (optional)
                </label>
                <input
                  id="ingest-run-id"
                  type="text"
                  value={runIdOverride}
                  onChange={(e) => setRunIdOverride(e.target.value)}
                  placeholder="auto-detected"
                  className="telemetry-input w-full font-mono text-xs"
                />
              </div>
            )}
            <div>
              <label htmlFor="ingest-eval-suite" className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Eval Suite (optional)
              </label>
              <input
                id="ingest-eval-suite"
                type="text"
                value={evalSuiteOverride}
                onChange={(e) => setEvalSuiteOverride(e.target.value)}
                placeholder={statusInfo?.default_eval_suite_id || 'uncheatable_v1'}
                className="telemetry-input w-full font-mono text-xs"
              />
            </div>
            <div>
              <label htmlFor="ingest-axis" className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
                Axis (optional)
              </label>
              <select
                id="ingest-axis"
                value={axisOverride}
                onChange={(e) => setAxisOverride(e.target.value)}
                className="telemetry-input w-full font-mono text-xs"
              >
                <option value="">Auto-infer axis</option>
                {EXPERIMENT_AXES.map((ax) => (
                  <option key={ax} value={ax}>
                    {ax}
                  </option>
                ))}
              </select>
            </div>
            <div className="flex flex-wrap items-center gap-4 pt-1 text-xs text-slate-300 sm:col-span-3">
              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={dryRun}
                  onChange={(e) => setDryRun(e.target.checked)}
                  className="accent-[#93b4ff]"
                />
                Dry-run preview (parse without writing)
              </label>
              {tab === 'upload' && (
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={autoIncidents}
                    onChange={(e) => setAutoIncidents(e.target.checked)}
                    className="accent-[#93b4ff]"
                  />
                  Auto-create Incidents from errors, warnings, OOM &amp; NaN
                </label>
              )}
            </div>
          </div>

          {/* Result Receipt */}
          {result && (
            <div
              data-testid="auto-ingest-result"
              className="space-y-2.5 rounded-xl border border-emerald-500/30 bg-emerald-500/[0.06] p-4 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 font-semibold text-emerald-200">
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                  {result.dry_run ? 'Dry-Run Parse Preview' : 'Ingested & Populated Graphs'}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {result.affected_run_ids.map((rid) => (
                    <Badge key={rid} tone="cyan">
                      {rid}
                    </Badge>
                  ))}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
                <div className="rounded-lg border border-white/[0.07] bg-black/50 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">STEP METRICS</div>
                  <div className="text-white">{result.step_metrics_written}</div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/50 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">EVAL RESULTS</div>
                  <div className="text-white">{result.eval_results_written}</div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/50 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">ANOMALIES</div>
                  <div className={result.loss_anomalies_written > 0 ? 'text-amber-300' : 'text-white'}>
                    {result.loss_anomalies_written}
                  </div>
                </div>
                <div className="rounded-lg border border-white/[0.07] bg-black/50 px-2.5 py-1.5">
                  <div className="text-[10px] text-slate-400">INCIDENTS / ERRS</div>
                  <div className={result.incidents_created_or_linked > 0 ? 'text-rose-300' : 'text-white'}>
                    {result.incidents_created_or_linked} / {result.error_events_logged}
                  </div>
                </div>
              </div>
              {result.warnings.length > 0 && (
                <div className="rounded-lg border border-amber-500/25 bg-amber-500/10 p-2 font-mono text-[10px] text-amber-200">
                  {result.warnings.join(' · ')}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] bg-[#06070a] px-6 py-3.5">
          <div className="font-mono text-[11px] text-slate-400">
            MCP tool: <code className="text-slate-200">auto_ingest_artifacts</code>
          </div>
          <div className="flex items-center gap-2">
            <button type="button" onClick={onClose} className="telemetry-btn-secondary">
              Close
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={tab === 'upload' ? handleRunUpload : handleRunScan}
              data-testid="auto-ingest-submit-btn"
              className="telemetry-btn-primary"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {submitting
                ? 'Ingesting…'
                : dryRun
                  ? 'Preview Parse'
                  : tab === 'upload'
                    ? 'Ingest & Populate Graphs'
                    : 'Scan & Auto-Populate'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
