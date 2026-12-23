import { useCallback, useEffect, useState } from 'react';
import { Cpu, Eye, EyeOff, HardDrive, KeyRound, Lock, Server, ShieldCheck } from 'lucide-react';
import { ApiError, reishiApi } from '../api/client';
import type {
  AuthStatusResponse,
  ConnectorsResponse,
  DivergenceAlertItem,
  ProvidersResponse,
  RelayBootstrapResponse,
  SealedEvalItem,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, ProviderStatusBadge, SeverityBadge } from '../components/StatusBadges';
import { formatBpb, formatTimestamp } from '../utils/format';

interface AuditInfraViewProps {
  refreshToken: number;
}

export function AuditInfraView({ refreshToken }: AuditInfraViewProps) {
  // Human-only admin token lives strictly in React state (never localStorage or hardcoded)
  const [adminToken, setAdminToken] = useState('');
  const [showToken, setShowToken] = useState(false);

  // Sealed audit state
  const [sealedResults, setSealedResults] = useState<SealedEvalItem[]>([]);
  const [divergenceAlerts, setDivergenceAlerts] = useState<DivergenceAlertItem[]>([]);
  const [auditLocked, setAuditLocked] = useState(false);
  const [auditLockDetail, setAuditLockDetail] = useState('');
  const [auditLoading, setAuditLoading] = useState(true);
  const [auditError, setAuditError] = useState<string | null>(null);

  // Infra & Auth state
  const [connectors, setConnectors] = useState<ConnectorsResponse | null>(null);
  const [providers, setProviders] = useState<ProvidersResponse | null>(null);
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(null);
  const [infraLoading, setInfraLoading] = useState(true);
  const [infraError, setInfraError] = useState<string | null>(null);

  // Scoped worker lease bootstrapper (available once human admin is unlocked)
  const [leaseWorkerId, setLeaseWorkerId] = useState('colab-worker-1');
  const [leaseKind, setLeaseKind] = useState<'colab_pull' | 'kaggle_pull'>('colab_pull');
  const [mintedLease, setMintedLease] = useState<RelayBootstrapResponse | null>(null);
  const [leaseError, setLeaseError] = useState<string | null>(null);
  const [mintingLease, setMintingLease] = useState(false);

  const fetchSealedAudit = useCallback(async (token: string) => {
    setAuditLoading(true);
    setAuditError(null);
    setAuditLocked(false);
    setAuditLockDetail('');
    try {
      const [res, alerts] = await Promise.all([
        reishiApi.getSealedAuditResults(token || undefined),
        reishiApi.getSealedAuditAlerts(token || undefined),
      ]);
      setSealedResults(res.items);
      setDivergenceAlerts(alerts.items);
    } catch (err) {
      if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
        setAuditLocked(true);
        setAuditLockDetail(err.detail);
        setSealedResults([]);
        setDivergenceAlerts([]);
      } else {
        setAuditError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setAuditLoading(false);
    }
  }, []);

  const fetchInfra = useCallback(async () => {
    setInfraLoading(true);
    setInfraError(null);
    try {
      const [connRes, provRes, authRes] = await Promise.all([
        reishiApi.getConnectors(),
        reishiApi.getProviders(),
        reishiApi.getAuthStatus().catch(() => null),
      ]);
      setConnectors(connRes);
      setProviders(provRes);
      setAuthStatus(authRes);
    } catch (err) {
      setInfraError(err instanceof Error ? err.message : String(err));
    } finally {
      setInfraLoading(false);
    }
  }, []);

  const handleMintWorkerLease = async (e: React.FormEvent) => {
    e.preventDefault();
    setMintingLease(true);
    setLeaseError(null);
    try {
      const res = await reishiApi.mintRelayBootstrapToken(
        {
          worker_id: leaseWorkerId.trim() || 'colab-worker-1',
          connector_kind: leaseKind,
          hardware_sku: leaseKind === 'colab_pull' ? 'colab-gpu' : 'kaggle-gpu',
          total_gpus: 1,
        },
        adminToken || undefined,
      );
      setMintedLease(res);
      void fetchInfra();
    } catch (err) {
      setLeaseError(err instanceof Error ? err.message : String(err));
    } finally {
      setMintingLease(false);
    }
  };

  useEffect(() => {
    void fetchSealedAudit(adminToken);
  }, [fetchSealedAudit, refreshToken]);

  useEffect(() => {
    void fetchInfra();
  }, [fetchInfra, refreshToken]);

  return (
    <div className="space-y-5">
      {/* Human-Only Sealed Audit Panel */}
      <div className="telemetry-panel overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-violet-400" />
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Sealed Holdout Audit (Human-Only)
              </h2>
              <p className="text-[11px] text-slate-400">
                Isolated from all MCP/operator roles. Enter an admin token to inspect in memory only.
              </p>
            </div>
          </div>

          <form
            className="flex flex-wrap items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              void fetchSealedAudit(adminToken);
            }}
          >
            <div className="relative">
              <input
                type={showToken ? 'text' : 'password'}
                value={adminToken}
                onChange={(e) => setAdminToken(e.target.value)}
                placeholder="X-Reishi-Admin-Token"
                aria-label="X-Reishi-Admin-Token"
                autoComplete="off"
                className="telemetry-input w-56 pr-8 font-mono text-xs"
              />
              <button
                type="button"
                onClick={() => setShowToken((v) => !v)}
                aria-label={showToken ? 'Hide admin token' : 'Show admin token'}
                className="absolute right-2 top-2 text-slate-400 hover:text-slate-200"
              >
                {showToken ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
              </button>
            </div>
            <button type="submit" className="telemetry-btn-primary">
              Unlock Audit
            </button>
          </form>
        </div>

        <div className="p-4">
          {auditLoading ? (
            <div className="py-8 text-center font-mono text-xs text-slate-400">
              Checking sealed audit authorization…
            </div>
          ) : auditLocked ? (
            <div
              data-testid="sealed-audit-locked"
              className="flex flex-col items-center justify-center rounded-xl border border-violet-500/30 bg-violet-950/20 px-6 py-8 text-center"
            >
              <Lock className="mb-2 h-6 w-6 text-violet-400" />
              <div className="text-sm font-semibold text-violet-200">
                Sealed Audit Isolation Active (HTTP 403)
              </div>
              <p className="mt-1 max-w-md text-xs text-slate-400">
                {auditLockDetail ||
                  'Sealed holdout metrics are strictly blocked unless human admin mode is enabled and a valid X-Reishi-Admin-Token is provided.'}
              </p>
            </div>
          ) : auditError ? (
            <ErrorBanner message={auditError} onRetry={() => fetchSealedAudit(adminToken)} />
          ) : (
            <div className="grid gap-5 lg:grid-cols-2">
              <div>
                <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-emerald-300">
                  <ShieldCheck className="h-4 w-4" />
                  Sealed Eval Results ({sealedResults.length})
                </div>
                {sealedResults.length === 0 ? (
                  <EmptyState
                    title="No Sealed Eval Results"
                    description="Authorized, but no sealed holdout evaluations have been recorded yet."
                  />
                ) : (
                  <div className="overflow-x-auto rounded-lg border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-800 bg-obsidian-950 font-mono text-[10px] uppercase text-slate-400">
                        <tr>
                          <th className="px-3 py-2">Run</th>
                          <th className="px-3 py-2">Suite</th>
                          <th className="px-3 py-2 text-right">Step</th>
                          <th className="px-3 py-2 text-right">BPB</th>
                          <th className="px-3 py-2 text-right">Gap</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono text-[11px] tabular-nums">
                        {sealedResults.map((row, idx) => (
                          <tr key={row.audit_id ?? `${row.run_id}-${idx}`}>
                            <td className="px-3 py-2 text-slate-200">{row.run_id}</td>
                            <td className="px-3 py-2 text-cyan-300">{row.sealed_suite_id}</td>
                            <td className="px-3 py-2 text-right text-slate-400">{row.step}</td>
                            <td className="px-3 py-2 text-right text-emerald-300">
                              {formatBpb(row.bpb)}
                            </td>
                            <td className="px-3 py-2 text-right text-amber-200">
                              {row.dev_vs_sealed_gap_bpb != null
                                ? formatBpb(row.dev_vs_sealed_gap_bpb)
                                : '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div>
                <div className="mb-2 flex items-center gap-2 text-xs font-semibold text-amber-300">
                  Divergence Alerts ({divergenceAlerts.length})
                </div>
                {divergenceAlerts.length === 0 ? (
                  <EmptyState
                    title="No Divergence Alerts"
                    description="No dev-vs-sealed generalization divergence alerts recorded."
                  />
                ) : (
                  <div className="space-y-2">
                    {divergenceAlerts.map((alert, idx) => (
                      <div
                        key={alert.alert_id ?? `${alert.run_id}-${idx}`}
                        className="rounded-lg border border-slate-800 bg-obsidian-950 p-3 text-xs"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-slate-100">
                            {alert.run_id} · {alert.sealed_suite_id}
                          </span>
                          <SeverityBadge severity={alert.severity} />
                        </div>
                        <div className="mt-1.5 flex flex-wrap gap-3 font-mono text-[11px] text-slate-400 tabular-nums">
                          <span>dev: {formatBpb(alert.dev_bpb)}</span>
                          <span>sealed: {formatBpb(alert.sealed_bpb)}</span>
                          <span className="text-rose-300">
                            Δ: {formatBpb(alert.gap_delta_bpb)}
                          </span>
                          {alert.created_at && (
                            <span className="ml-auto text-[10px] text-slate-500">
                              {formatTimestamp(alert.created_at)}
                            </span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Admin-Only Scoped Worker Lease Generator */}
              <div className="lg:col-span-2 rounded-lg border border-slate-800 bg-obsidian-950 p-3">
                <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-[11px] font-semibold text-slate-100">
                      Mint Scoped Ephemeral Worker Lease (Colab / Kaggle)
                    </div>
                    <div className="text-[11px] text-slate-400">
                      Issues a time-limited HMAC worker token without exposing REISHI_RELAY_SECRET.
                    </div>
                  </div>
                </div>
                <form className="flex flex-wrap items-center gap-2" onSubmit={handleMintWorkerLease}>
                  <input
                    type="text"
                    value={leaseWorkerId}
                    onChange={(e) => setLeaseWorkerId(e.target.value)}
                    aria-label="Worker ID"
                    placeholder="colab-worker-1"
                    className="rounded-md border border-slate-700 bg-obsidian-900 px-2.5 py-1.5 font-mono text-xs text-slate-100"
                  />
                  <select
                    value={leaseKind}
                    onChange={(e) => setLeaseKind(e.target.value as 'colab_pull' | 'kaggle_pull')}
                    aria-label="Worker Connector Kind"
                    className="rounded-md border border-slate-700 bg-obsidian-900 px-2.5 py-1.5 font-mono text-xs text-slate-100"
                  >
                    <option value="colab_pull">colab_pull</option>
                    <option value="kaggle_pull">kaggle_pull</option>
                  </select>
                  <button
                    type="submit"
                    disabled={mintingLease}
                    className="rounded-md border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 font-mono text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
                  >
                    {mintingLease ? 'Minting…' : 'Mint Worker Lease'}
                  </button>
                </form>
                {leaseError && (
                  <div className="mt-2 font-mono text-[11px] text-rose-300">{leaseError}</div>
                )}
                {mintedLease && (
                  <div className="mt-2.5 rounded border border-emerald-500/30 bg-emerald-500/5 p-2.5 font-mono text-[11px]">
                    <div className="text-emerald-300">
                      Lease minted for {mintedLease.worker_id} ({mintedLease.connector_kind}) · expires{' '}
                      {formatTimestamp(mintedLease.expires_at)}
                    </div>
                    <div className="mt-1 break-all text-slate-200" data-testid="minted-worker-token">
                      {mintedLease.token}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {infraError && <ErrorBanner message={infraError} onRetry={fetchInfra} />}

      {/* Zero-Export OAuth & Credential Discovery */}
      {authStatus && (
        <div className="telemetry-panel p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-amber-400" />
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Authentication &amp; OAuth Credential Discovery
                </h2>
                <p className="text-[11px] text-slate-400">
                  Auto-discovers GitHub CLI OAuth (`gh`), Hugging Face CLI tokens, and local 0600 secrets (values never leave the host).
                </p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              {authStatus.tailscale_login && (
                <Badge tone="blue">Tailscale: {authStatus.tailscale_login}</Badge>
              )}
              <Badge tone={authStatus.tailscale_admin_enabled ? 'emerald' : 'slate'}>
                {authStatus.tailscale_admin_enabled ? 'Tailscale Admin SSO On' : 'Token Admin Auth'}
              </Badge>
            </div>
          </div>

          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {authStatus.credentials.map((cred) => (
              <div
                key={cred.name}
                className="rounded-lg border border-slate-800 bg-obsidian-950 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-slate-100">{cred.name}</span>
                  <Badge tone={cred.configured ? 'emerald' : 'amber'}>
                    {cred.configured ? cred.source : 'missing'}
                  </Badge>
                </div>
                <div className="mt-1.5 truncate font-mono text-[10px] text-slate-400" title={cred.detail}>
                  {cred.detail}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Compute Connectors */}
      <div className="telemetry-panel p-4">
        <div className="mb-3 flex items-center gap-2">
          <Server className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">Compute Connectors &amp; Local Host</h2>
        </div>

        {infraLoading && !connectors ? (
          <div className="py-6 text-center font-mono text-xs text-slate-400">
            Loading compute connectors…
          </div>
        ) : connectors ? (
          <div className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-obsidian-950 p-3">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase text-slate-500">
                  <Cpu className="h-3.5 w-3.5" />
                  Local CPU Cores
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-slate-100 tabular-nums">
                  {connectors.local_host.cpu_count}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-obsidian-950 p-3">
                <div className="font-mono text-[10px] uppercase text-slate-500">Local Host RAM</div>
                <div className="mt-1 font-mono text-lg font-semibold text-slate-100 tabular-nums">
                  {connectors.local_host.ram_gb.toFixed(1)} GB
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-obsidian-950 p-3">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase text-slate-500">
                  <HardDrive className="h-3.5 w-3.5" />
                  Free Disk
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-slate-100 tabular-nums">
                  {connectors.local_host.free_disk_gb.toFixed(1)} GB
                </div>
              </div>
            </div>

            {connectors.connectors.length === 0 ? (
              <EmptyState
                title="No Remote Pull-Workers Registered"
                description="Register bare-metal GPU nodes, Colab/Kaggle pull-workers, or TPU/Tenstorrent hosts to dispatch remote runs."
              />
            ) : (
              <div className="overflow-x-auto rounded-lg border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 bg-obsidian-950 font-mono text-[10px] uppercase text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Node</th>
                      <th className="px-3 py-2">Kind</th>
                      <th className="px-3 py-2">SKU</th>
                      <th className="px-3 py-2">Mode</th>
                      <th className="px-3 py-2 text-right">GPUs</th>
                      <th className="px-3 py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
                    {connectors.connectors.map((c, idx) => (
                      <tr key={c.node_id ?? c.id ?? idx}>
                        <td className="px-3 py-2 text-slate-100">
                          {c.node_id ?? c.name ?? c.id ?? `node-${idx}`}
                        </td>
                        <td className="px-3 py-2 text-cyan-300">{c.connector_kind ?? '—'}</td>
                        <td className="px-3 py-2 text-slate-300">{c.hardware_sku ?? '—'}</td>
                        <td className="px-3 py-2 text-slate-400">{c.dispatch_mode ?? '—'}</td>
                        <td className="px-3 py-2 text-right text-slate-200 tabular-nums">
                          {c.free_gpus != null && c.total_gpus != null
                            ? `${c.free_gpus}/${c.total_gpus}`
                            : '—'}
                        </td>
                        <td className="px-3 py-2">
                          <ProviderStatusBadge status={c.health_status ?? c.status ?? 'offline'} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : null}
      </div>

      {/* Model Providers & Role Routing */}
      <div className="telemetry-panel p-4">
        <div className="mb-3 flex items-center gap-2">
          <Cpu className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Model Providers &amp; Role Routing Matrix
          </h2>
        </div>

        {infraLoading && !providers ? (
          <div className="py-6 text-center font-mono text-xs text-slate-400">
            Loading model providers…
          </div>
        ) : providers ? (
          <div className="grid gap-5 lg:grid-cols-2">
            <div>
              <div className="mb-2 font-mono text-[10px] uppercase text-slate-500">
                Providers ({providers.providers.length})
              </div>
              {providers.providers.length === 0 ? (
                <EmptyState
                  title="No Model Providers Configured"
                  description="Configure ACP/AGY subscriptions, local OpenAI-compatible servers, or direct APIs in config/reishi.toml."
                />
              ) : (
                <div className="space-y-2">
                  {providers.providers.map((p) => (
                    <div
                      key={p.provider_id}
                      className="rounded-lg border border-slate-800 bg-obsidian-950 p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono font-semibold text-slate-100">
                          {p.provider_id}
                        </span>
                        <ProviderStatusBadge status={p.status} />
                      </div>
                      <div className="mt-1 flex flex-wrap gap-2 font-mono text-[10px] text-slate-400">
                        {p.provider_kind && <Badge tone="blue">{p.provider_kind}</Badge>}
                        {p.default_model && <span>model: {p.default_model}</span>}
                        {p.billing_mode && <span>billing: {p.billing_mode}</span>}
                      </div>
                      {p.detail && (
                        <div className="mt-1 text-[11px] text-slate-500">{p.detail}</div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div>
              <div className="mb-2 font-mono text-[10px] uppercase text-slate-500">
                Role Routing Matrix
              </div>
              {Object.keys(providers.role_routing).length === 0 ? (
                <EmptyState
                  title="No Role Routes Defined"
                  description="Role-to-provider fallback chains will appear once providers are assigned roles."
                />
              ) : (
                <div className="space-y-2">
                  {Object.entries(providers.role_routing).map(([role, chain]) => (
                    <div
                      key={role}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-obsidian-950 px-3 py-2.5 text-xs"
                    >
                      <span className="font-mono font-semibold text-cyan-300">{role}</span>
                      <div className="flex flex-wrap items-center gap-1.5">
                        {chain.length === 0 ? (
                          <span className="font-mono text-[10px] text-slate-500">unassigned</span>
                        ) : (
                          chain.map((id, i) => (
                            <span key={`${role}-${id}`} className="flex items-center gap-1">
                              {i > 0 && <span className="text-slate-600">→</span>}
                              <Badge tone={i === 0 ? 'emerald' : 'slate'}>{id}</Badge>
                            </span>
                          ))
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
