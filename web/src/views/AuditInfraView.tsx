import { useCallback, useEffect, useState } from 'react';
import {
  Cloud,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  HardDrive,
  KeyRound,
  Lock,
  Server,
  ShieldCheck,
} from 'lucide-react';
import { ApiError, reishiApi } from '../api/client';
import type {
  AuthStatusResponse,
  ColabAuthStatus,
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
  const [colabAuth, setColabAuth] = useState<ColabAuthStatus | null>(null);
  const [colabOAuthStarting, setColabOAuthStarting] = useState(false);
  const [colabOAuthPolling, setColabOAuthPolling] = useState(false);
  const [colabOAuthUrl, setColabOAuthUrl] = useState<string | null>(null);
  const [colabOAuthError, setColabOAuthError] = useState<string | null>(null);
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
      const [connRes, provRes, authRes, colabRes] = await Promise.all([
        reishiApi.getConnectors(),
        reishiApi.getProviders(),
        reishiApi.getAuthStatus().catch(() => null),
        reishiApi.getColabAuthStatus().catch(() => null),
      ]);
      setConnectors(connRes);
      setProviders(provRes);
      setAuthStatus(authRes);
      setColabAuth(colabRes);
      if (colabRes?.authenticated) {
        setColabOAuthPolling(false);
        setColabOAuthUrl(null);
        setColabOAuthError(null);
      } else if (colabRes?.oauth_flow_state === 'pending_consent') {
        if (colabRes.oauth_auth_url) {
          setColabOAuthUrl(colabRes.oauth_auth_url);
        }
        setColabOAuthPolling(true);
      }
    } catch (err) {
      setInfraError(err instanceof Error ? err.message : String(err));
    } finally {
      setInfraLoading(false);
    }
  }, []);

  const handleStartColabOAuth = async () => {
    setColabOAuthStarting(true);
    setColabOAuthError(null);
    try {
      const res = await reishiApi.startColabOAuth();
      if (res.already_authenticated || res.state === 'authenticated') {
        setColabOAuthPolling(false);
        setColabOAuthUrl(null);
        const refreshed = await reishiApi.getColabAuthStatus().catch(() => null);
        if (refreshed) {
          setColabAuth(refreshed);
        } else {
          setColabAuth((prev) => ({
            cli_installed: prev?.cli_installed ?? true,
            cli_path: prev?.cli_path ?? null,
            cli_version: prev?.cli_version ?? null,
            authenticated: true,
            auth_strategy: prev?.auth_strategy ?? 'oauth2',
            email: res.email ?? prev?.email ?? null,
            scopes: prev?.scopes ?? [],
            keychain_backed: prev?.keychain_backed ?? true,
            usage_summary: prev?.usage_summary ?? null,
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            detail: res.detail,
          }));
        }
      } else if (res.state === 'pending_consent') {
        setColabOAuthUrl(res.auth_url);
        setColabOAuthPolling(true);
      } else {
        setColabOAuthPolling(false);
        setColabOAuthError(res.detail || 'Failed to start Google Colab OAuth flow.');
      }
    } catch (err) {
      setColabOAuthPolling(false);
      setColabOAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      setColabOAuthStarting(false);
    }
  };

  useEffect(() => {
    if (!colabOAuthPolling) return;
    let cancelled = false;
    let inFlight = false;

    const pollOnce = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      try {
        const status = await reishiApi.getColabAuthStatus();
        if (cancelled) return;
        setColabAuth(status);
        if (status.oauth_auth_url) {
          setColabOAuthUrl(status.oauth_auth_url);
        }
        if (status.authenticated || status.oauth_flow_state === 'authenticated') {
          setColabOAuthPolling(false);
          setColabOAuthUrl(null);
          setColabOAuthError(null);
        } else if (status.oauth_flow_state === 'error') {
          setColabOAuthPolling(false);
          setColabOAuthError(status.detail || 'Google Colab OAuth flow failed.');
        }
      } catch {
        // Keep polling gracefully on transient errors
      } finally {
        inFlight = false;
      }
    };

    const timer = window.setInterval(() => {
      void pollOnce();
    }, 1500);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [colabOAuthPolling]);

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
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.075] px-4 py-3.5">
          <div className="flex items-center gap-2.5">
            <Lock className="h-4 w-4 text-violet-400" />
            <div>
              <h2 className="text-sm font-medium tracking-tight text-white">
                Sealed Holdout Audit (Human-Only)
              </h2>
              <p className="text-[11px] text-slate-400">
                Isolated from all MCP/operator roles and dataset exports. Enter an admin token to inspect in memory only.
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
      {(authStatus || colabAuth) && (
        <div className="telemetry-panel p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-amber-400" />
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Authentication &amp; OAuth Credential Discovery
                </h2>
                <p className="text-[11px] text-slate-400">
                  Auto-discovers GitHub CLI OAuth (`gh`), Hugging Face CLI tokens, Google Colab OS keychain OAuth, and local 0600 secrets (values never leave the host).
                </p>
              </div>
            </div>
            {authStatus && (
              <div className="flex flex-wrap items-center gap-1.5">
                {authStatus.tailscale_login && (
                  <Badge tone="blue">Tailscale: {authStatus.tailscale_login}</Badge>
                )}
                <Badge tone={authStatus.tailscale_admin_enabled ? 'emerald' : 'slate'}>
                  {authStatus.tailscale_admin_enabled ? 'Tailscale Admin SSO On' : 'Token Admin Auth'}
                </Badge>
              </div>
            )}
          </div>

          {authStatus && (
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
          )}

          {/* Google Colab OAuth (OS Keychain) Row */}
          <div
            data-testid="audit-colab-oauth-row"
            className="mt-3 rounded-lg border border-white/[0.08] bg-[#040507] p-3 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <Cloud className="h-4 w-4 shrink-0 text-[#93b4ff]" />
                <span className="font-mono font-semibold text-slate-100">
                  Google Colab OAuth (OS Keychain)
                </span>
                {colabAuth?.authenticated ? (
                  <Badge tone="emerald">
                    ✓ Connected: {colabAuth.email ?? 'Google account'}
                    {colabAuth.keychain_backed ? ' (OS keychain)' : ''}
                  </Badge>
                ) : colabOAuthPolling || colabAuth?.oauth_flow_state === 'pending_consent' ? (
                  <Badge tone="cyan">Pending OAuth consent…</Badge>
                ) : colabAuth && !colabAuth.cli_installed ? (
                  <Badge tone="amber">CLI not installed</Badge>
                ) : (
                  <Badge tone="slate">Not connected</Badge>
                )}
                {colabAuth?.usage_summary && (
                  <span
                    title={colabAuth.usage_summary}
                    className="inline-flex max-w-full items-center truncate rounded-md border border-blue-500/30 bg-blue-500/10 px-2 py-0.5 font-mono text-[10.5px] font-medium text-blue-300"
                  >
                    <span className="truncate">{colabAuth.usage_summary}</span>
                  </span>
                )}
              </div>

              <button
                type="button"
                onClick={() => void handleStartColabOAuth()}
                disabled={colabOAuthStarting || (colabAuth !== null && !colabAuth.cli_installed)}
                className="telemetry-btn-subtle"
              >
                <KeyRound className="h-3.5 w-3.5" />
                {colabOAuthStarting
                  ? 'Starting OAuth…'
                  : colabOAuthPolling
                    ? 'Waiting for OAuth…'
                    : colabAuth?.authenticated
                      ? 'Reconnect Colab (OAuth)'
                      : 'Connect Colab (OAuth)'}
              </button>
            </div>

            {colabAuth?.detail && (
              <div className="mt-1.5 font-mono text-[10.5px] text-slate-400">
                {colabAuth.detail}
              </div>
            )}

            {(colabOAuthUrl || colabAuth?.oauth_auth_url) && !colabAuth?.authenticated && (
              <div
                data-testid="audit-colab-oauth-consent"
                className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#93b4ff]/30 bg-[#93b4ff]/[0.07] px-3 py-2"
              >
                <div className="min-w-0 flex-1">
                  <div className="text-[11px] font-medium text-[#b4ccff]">
                    Authorize Google Colab CLI in your browser — credentials save directly to OS keychain:
                  </div>
                  <a
                    href={colabOAuthUrl ?? colabAuth?.oauth_auth_url ?? '#'}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-0.5 inline-flex items-center gap-1 break-all font-mono text-[11px] text-[#93b4ff] underline decoration-[#93b4ff]/40 hover:text-white"
                  >
                    {colabOAuthUrl ?? colabAuth?.oauth_auth_url}
                    <ExternalLink className="h-3 w-3 shrink-0" />
                  </a>
                </div>
                {colabOAuthPolling && <Badge tone="cyan">Polling OS keychain…</Badge>}
              </div>
            )}

            {colabOAuthError && (
              <div className="mt-2 font-mono text-[11px] text-rose-300">{colabOAuthError}</div>
            )}
          </div>
        </div>
      )}

      {/* Compute Connectors */}
      <div className="telemetry-panel p-4">
        <div className="mb-3 flex items-center gap-2">
          <Server className="h-4 w-4 text-[#93b4ff]" />
          <h2 className="text-sm font-medium tracking-tight text-white">Compute Connectors &amp; Local Host</h2>
        </div>

        {infraLoading && !connectors ? (
          <div className="py-6 text-center font-mono text-xs text-slate-400">
            Loading compute connectors…
          </div>
        ) : connectors ? (
          <div className="space-y-4">
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase text-slate-500">
                  <Cpu className="h-3.5 w-3.5" />
                  Local CPU Cores
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
                  {connectors.local_host.cpu_count}
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="font-mono text-[10px] uppercase text-slate-500">Local Host RAM</div>
                <div className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
                  {connectors.local_host.ram_gb.toFixed(1)} GB
                </div>
              </div>
              <div className="telemetry-kpi-card p-3">
                <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase text-slate-500">
                  <HardDrive className="h-3.5 w-3.5" />
                  Free Disk
                </div>
                <div className="mt-1 font-mono text-lg font-semibold text-white tabular-nums">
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
