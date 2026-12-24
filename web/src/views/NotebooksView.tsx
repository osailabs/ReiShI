import { useCallback, useEffect, useState } from 'react';
import { BookOpen, Play, Plus, Radio, Terminal } from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  NotebookCell,
  NotebookDetail,
  NotebookExecuteResult,
  NotebookGatewayStatus,
  NotebookItem,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge } from '../components/StatusBadges';

interface NotebooksViewProps {
  refreshToken: number;
}

export function NotebooksView({ refreshToken }: NotebooksViewProps) {
  const [notebooks, setNotebooks] = useState<NotebookItem[]>([]);
  const [gateway, setGateway] = useState<NotebookGatewayStatus | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<NotebookDetail | null>(null);
  const [cellSources, setCellSources] = useState<string[]>([]);
  const [cellResults, setCellResults] = useState<Record<number, NotebookExecuteResult>>({});
  const [runningCell, setRunningCell] = useState<number | null>(null);

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Create notebook form
  const [showCreate, setShowCreate] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newKernel, setNewKernel] = useState('local_jupyter');
  const [creating, setCreating] = useState(false);

  const fetchListAndGateway = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [nbRes, gwRes] = await Promise.all([
        reishiApi.getNotebooks(),
        reishiApi.getNotebookGatewayStatus().catch(() => null),
      ]);
      setNotebooks(nbRes.items);
      if (gwRes) setGateway(gwRes);
      setSelectedId((prev) => {
        if (prev && nbRes.items.some((n) => n.notebook_id === prev)) return prev;
        return nbRes.items[0]?.notebook_id ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchListAndGateway();
  }, [fetchListAndGateway, refreshToken]);

  const fetchDetail = useCallback(async (notebookId: string) => {
    setDetailLoading(true);
    setError(null);
    try {
      const res = await reishiApi.getNotebook(notebookId);
      setDetail(res);
      setCellSources(res.cells.map((c) => c.source));
      setCellResults({});
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setDetail(null);
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setCellSources([]);
      return;
    }
    void fetchDetail(selectedId);
  }, [selectedId, fetchDetail]);

  const handleCreateNotebook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const created = await reishiApi.createNotebook({
        title: newTitle.trim(),
        kernel_target: newKernel,
        cells: [{ cell_type: 'code', source: '' }],
      });
      setNewTitle('');
      setShowCreate(false);
      await fetchListAndGateway();
      setSelectedId(created.notebook_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  };

  const handleAddCell = (cellType: 'code' | 'markdown') => {
    if (!detail) return;
    const newCell: NotebookCell = { cell_type: cellType, source: '', outputs: [] };
    setDetail({ ...detail, cells: [...detail.cells, newCell] });
    setCellSources((prev) => [...prev, '']);
  };

  const handleRunCell = async (cellIndex: number) => {
    if (!detail) return;
    setRunningCell(cellIndex);
    setError(null);
    try {
      const res = await reishiApi.executeNotebookCell(detail.notebook_id, {
        cell_index: cellIndex,
        source: cellSources[cellIndex] ?? '',
      });
      setCellResults((prev) => ({ ...prev, [cellIndex]: res }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningCell(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* Top Gateway Bar */}
      <div className="telemetry-panel flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-[#93b4ff]" />
            <h2 className="text-sm font-medium tracking-tight text-white">Notebook Workbench</h2>
          </div>
          {gateway ? (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <Badge tone={gateway.enabled && gateway.reachable ? 'emerald' : gateway.enabled ? 'amber' : 'slate'}>
                <Radio className="h-3 w-3" />
                {!gateway.enabled
                  ? 'gateway disabled'
                  : gateway.reachable
                    ? 'gateway reachable'
                    : 'gateway unreachable'}
              </Badge>
              {gateway.gateway_url && (
                <span className="font-mono text-[11px] text-slate-400">
                  {gateway.gateway_url}
                </span>
              )}
              {gateway.detail && (
                <span className="text-[11px] text-slate-500">({gateway.detail})</span>
              )}
            </div>
          ) : (
            <Badge tone="slate">gateway status unavailable</Badge>
          )}
        </div>

        <button
          type="button"
          onClick={() => setShowCreate((v) => !v)}
          className="telemetry-btn-primary"
        >
          <Plus className="h-3.5 w-3.5" />
          New Notebook
        </button>
      </div>

      {showCreate && (
        <form onSubmit={handleCreateNotebook} className="telemetry-panel flex flex-wrap items-end gap-3 p-4">
          <div className="flex-1 min-w-[220px]">
            <label htmlFor="nb-title" className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
              Notebook Title
            </label>
            <input
              id="nb-title"
              type="text"
              required
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="e.g. Spectral rank audit — run_0042"
              className="telemetry-input w-full text-xs"
            />
          </div>
          <div>
            <label htmlFor="nb-kernel" className="mb-1 block font-mono text-[10px] uppercase text-slate-400">
              Kernel Target
            </label>
            <select
              id="nb-kernel"
              value={newKernel}
              onChange={(e) => setNewKernel(e.target.value)}
              className="telemetry-input font-mono text-xs"
            >
              <option value="local_jupyter">local_jupyter</option>
              <option value="tailnet_gpu">tailnet_gpu</option>
              <option value="colab_bridge">colab_bridge</option>
              <option value="kaggle_bridge">kaggle_bridge</option>
            </select>
          </div>
          <button type="submit" disabled={creating} className="telemetry-btn-primary">
            {creating ? 'Creating…' : 'Create'}
          </button>
          <button
            type="button"
            onClick={() => setShowCreate(false)}
            className="telemetry-btn-secondary"
          >
            Cancel
          </button>
        </form>
      )}

      {error && <ErrorBanner message={error} onRetry={fetchListAndGateway} />}

      {loading && notebooks.length === 0 ? (
        <div className="telemetry-panel flex h-64 items-center justify-center font-mono text-xs text-slate-400">
          Loading notebooks…
        </div>
      ) : notebooks.length === 0 ? (
        <EmptyState
          icon={<BookOpen className="h-5 w-5" />}
          title="No Workbench Notebooks Yet"
          description="Create your first interactive analysis notebook to run Python probes against DuckDB telemetry, inspect weight spectra, or execute remote kernel commands."
          action={
            <button
              type="button"
              onClick={() => setShowCreate(true)}
              className="telemetry-btn-primary"
            >
              <Plus className="h-3.5 w-3.5" />
              Create First Notebook
            </button>
          }
        />
      ) : (
        <div className="grid gap-5 xl:grid-cols-12">
          {/* Notebook List */}
          <div className="telemetry-panel overflow-hidden xl:col-span-3">
            <div className="border-b border-white/[0.075] px-3.5 py-2.5 text-xs font-medium text-slate-200">
              Notebooks ({notebooks.length})
            </div>
            <div className="divide-y divide-white/[0.05]">
              {notebooks.map((nb) => {
                const active = nb.notebook_id === selectedId;
                return (
                  <button
                    key={nb.notebook_id}
                    type="button"
                    onClick={() => setSelectedId(nb.notebook_id)}
                    className={`w-full px-3.5 py-3 text-left transition ${
                      active
                        ? 'border-l-2 border-[#93b4ff] bg-[#93b4ff]/[0.08]'
                        : 'hover:bg-white/[0.025]'
                    }`}
                  >
                    <div className="truncate text-xs font-semibold text-slate-100">
                      {nb.title}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      {nb.kernel_target && <Badge tone="blue">{nb.kernel_target}</Badge>}
                      {typeof nb.cell_count === 'number' && (
                        <span className="font-mono text-[10px] text-slate-500">
                          {nb.cell_count} cells
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Active Notebook Cells */}
          <div className="space-y-4 xl:col-span-9">
            {detailLoading ? (
              <div className="telemetry-panel flex h-48 items-center justify-center font-mono text-xs text-slate-400">
                Loading notebook cells…
              </div>
            ) : detail ? (
              <>
                <div className="telemetry-panel flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">{detail.title}</h3>
                    <div className="mt-0.5 flex items-center gap-2 font-mono text-[10px] text-slate-400">
                      <span>{detail.notebook_id}</span>
                      {detail.kernel_target && (
                        <Badge tone="cyan">{detail.kernel_target}</Badge>
                      )}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleAddCell('code')}
                      className="telemetry-btn-secondary"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Code Cell
                    </button>
                    <button
                      type="button"
                      onClick={() => handleAddCell('markdown')}
                      className="telemetry-btn-secondary"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Markdown
                    </button>
                  </div>
                </div>

                {detail.cells.length === 0 ? (
                  <EmptyState
                    icon={<Terminal className="h-5 w-5" />}
                    title="Notebook Has No Cells"
                    description="Add a Python code cell to execute live telemetry queries."
                    action={
                      <button
                        type="button"
                        onClick={() => handleAddCell('code')}
                        className="telemetry-btn-primary"
                      >
                        <Plus className="h-3.5 w-3.5" />
                        Add Code Cell
                      </button>
                    }
                  />
                ) : (
                  detail.cells.map((cell, idx) => {
                    const result = cellResults[idx];
                    const isCode = cell.cell_type === 'code';
                    return (
                      <div key={idx} className="telemetry-panel overflow-hidden">
                        <div className="flex items-center justify-between border-b border-slate-800 bg-obsidian-950/70 px-3.5 py-2">
                          <div className="flex items-center gap-2 font-mono text-[11px]">
                            <span className="text-slate-500">[{idx}]</span>
                            <Badge tone={isCode ? 'cyan' : 'slate'}>{cell.cell_type}</Badge>
                          </div>
                          {isCode && (
                            <button
                              type="button"
                              onClick={() => handleRunCell(idx)}
                              disabled={runningCell !== null}
                              className="telemetry-btn-primary"
                            >
                              <Play className="h-3 w-3" />
                              {runningCell === idx ? 'Running…' : 'Run Cell'}
                            </button>
                          )}
                        </div>
                        <div className="p-3">
                          <textarea
                            rows={isCode ? 5 : 3}
                            value={cellSources[idx] ?? ''}
                            onChange={(e) => {
                              const next = [...cellSources];
                              next[idx] = e.target.value;
                              setCellSources(next);
                            }}
                            aria-label={`${isCode ? 'Code' : 'Markdown'} cell ${idx}`}
                            placeholder={
                              isCode ? '# Enter Python code to execute…' : 'Enter markdown note…'
                            }
                            className={`telemetry-input w-full text-xs ${
                              isCode ? 'font-mono text-emerald-100' : 'text-slate-200'
                            }`}
                          />
                        </div>

                        {result && (
                          <div
                            data-testid={`cell-output-${idx}`}
                            className="border-t border-slate-800 bg-obsidian-950 p-3 font-mono text-[11px]"
                          >
                            <div className="mb-2 flex items-center justify-between text-[10px]">
                              <Badge tone={result.returncode === 0 ? 'emerald' : 'rose'}>
                                exit {result.returncode}
                              </Badge>
                              <span className="text-slate-400">
                                {result.elapsed_ms.toFixed(1)} ms
                              </span>
                            </div>
                            {result.stdout && (
                              <pre className="overflow-x-auto whitespace-pre-wrap rounded border border-slate-800 bg-obsidian-900 p-2.5 text-slate-200">
                                {result.stdout}
                              </pre>
                            )}
                            {result.stderr && (
                              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded border border-rose-500/30 bg-rose-950/30 p-2.5 text-rose-200">
                                {result.stderr}
                              </pre>
                            )}
                            {!result.stdout && !result.stderr && result.outputs.length === 0 && (
                              <div className="text-slate-500">(No output emitted)</div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </>
            ) : null}
          </div>
        </div>
      )}
    </div>
  );
}
