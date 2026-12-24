import { useCallback, useEffect, useState } from 'react';
import {
  Bell,
  CheckCircle2,
  Cloud,
  Cpu,
  ExternalLink,
  Eye,
  EyeOff,
  GitPullRequest,
  HardDrive,
  KeyRound,
  Lock,
  RefreshCw,
  Send,
  Server,
  ShieldCheck,
  Terminal,
  Zap,
} from 'lucide-react';
import { ApiError, reishiApi } from '../api/client';
import type {
  AuthStatusResponse,
  ColabAuthStatus,
  ConnectorsResponse,
  DivergenceAlertItem,
  LightningAuthStatus,
  NotificationStatusResponse,
  ProvidersResponse,
  RelayBootstrapResponse,
  RemoteHostListResponse,
  RemoteHostProbeResponse,
  SealedEvalItem,
  TenstorrentDeviceTelemetryItem,
  WebhookDeliveryResponse,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge, ProviderStatusBadge, SeverityBadge } from '../components/StatusBadges';
import { formatBpb, formatTimestamp } from '../utils/format';

interface AuditInfraViewProps {
  refreshToken: number;
}

const CANONICAL_NOTIFICATION_EVENTS = [
  'frontier_promotion',
  'critical_integrity',
  'approval_requested',
  'run_failure',
  'graduation_pr',
] as const;

function formatWebhookFormatLabel(fmt: string | null | undefined): string {
  const normalized = (fmt ?? '').trim().toLowerCase();
  if (normalized === 'discord') return 'Discord';
  if (normalized === 'slack') return 'Slack';
  if (normalized === 'generic') return 'Generic';
  if (!normalized) return 'Generic';
  return normalized.charAt(0).toUpperCase() + normalized.slice(1);
}

function formatGbValue(value: number): string {
  return Math.abs(value - Math.round(value)) < 0.05 ? String(Math.round(value)) : value.toFixed(1);
}

function formatTenstorrentTelemetryBadge(
  driver: string | null,
  dev: TenstorrentDeviceTelemetryItem,
  totalDevices: number,
): string {
  const parts: string[] = [];
  if (driver && driver.trim() !== '') {
    parts.push(driver.toUpperCase().startsWith('TT-KMD') ? driver : `TT-KMD ${driver}`);
  }
  if (totalDevices > 1) {
    parts.push(`#${dev.device_index}`);
  }
  if (dev.aiclk_mhz != null) {
    parts.push(`${Math.round(dev.aiclk_mhz)} MHz`);
  }
  if (dev.asic_temp_c != null) {
    parts.push(`${dev.asic_temp_c.toFixed(1)}°C`);
  }
  if (dev.tdp_watts != null) {
    parts.push(`${Math.round(dev.tdp_watts)}W`);
  }
  if (dev.fan_rpm != null) {
    parts.push(`${Math.round(dev.fan_rpm)} RPM`);
  }
  return parts.length > 0 ? parts.join(' · ') : `Tenstorrent #${dev.device_index}`;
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
  const [connectors, setConnectors] = useState<ConnectorsResponse | null>(() =>
    reishiApi.peekCache<ConnectorsResponse>('/api/connectors'),
  );
  const [providers, setProviders] = useState<ProvidersResponse | null>(() =>
    reishiApi.peekCache<ProvidersResponse>('/api/providers'),
  );
  const [authStatus, setAuthStatus] = useState<AuthStatusResponse | null>(() =>
    reishiApi.peekCache<AuthStatusResponse>('/api/auth/status'),
  );
  const [colabAuth, setColabAuth] = useState<ColabAuthStatus | null>(() =>
    reishiApi.peekCache<ColabAuthStatus>('/api/colab/auth/status'),
  );
  const [lightningAuth, setLightningAuth] = useState<LightningAuthStatus | null>(() =>
    reishiApi.peekCache<LightningAuthStatus>('/api/lightning/auth/status'),
  );
  const [remoteHostsData, setRemoteHostsData] = useState<RemoteHostListResponse | null>(() =>
    reishiApi.peekCache<RemoteHostListResponse>('/api/remote-hosts'),
  );
  const [notificationStatus, setNotificationStatus] = useState<NotificationStatusResponse | null>(
    () => reishiApi.peekCache<NotificationStatusResponse>('/api/notifications/status'),
  );
  const [testingWebhook, setTestingWebhook] = useState(false);
  const [webhookTestResult, setWebhookTestResult] = useState<WebhookDeliveryResponse | null>(null);
  const [webhookTestError, setWebhookTestError] = useState<string | null>(null);
  const [probingHostId, setProbingHostId] = useState<string | null>(null);
  const [probeResults, setProbeResults] = useState<Record<string, RemoteHostProbeResponse>>({});
  const [probeErrors, setProbeErrors] = useState<Record<string, string>>({});
  const [colabOAuthStarting, setColabOAuthStarting] = useState(false);
  const [colabOAuthPolling, setColabOAuthPolling] = useState(false);
  const [colabOAuthUrl, setColabOAuthUrl] = useState<string | null>(null);
  const [colabOAuthError, setColabOAuthError] = useState<string | null>(null);
  const [lightningOAuthStarting, setLightningOAuthStarting] = useState(false);
  const [lightningOAuthPolling, setLightningOAuthPolling] = useState(false);
  const [lightningOAuthUrl, setLightningOAuthUrl] = useState<string | null>(null);
  const [lightningOAuthCode, setLightningOAuthCode] = useState('');
  const [lightningOAuthSubmitting, setLightningOAuthSubmitting] = useState(false);
  const [lightningOAuthError, setLightningOAuthError] = useState<string | null>(null);
  const [infraLoading, setInfraLoading] = useState<boolean>(
    () => reishiApi.peekCache<ConnectorsResponse>('/api/connectors') === null,
  );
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
    if (reishiApi.peekCache<ConnectorsResponse>('/api/connectors') === null) {
      setInfraLoading(true);
    }
    setInfraError(null);
    try {
      const [
        connRes,
        provRes,
        authRes,
        colabRes,
        lightningRes,
        remoteHostsRes,
        notifRes,
      ] = await Promise.all([
        reishiApi.getConnectors(),
        reishiApi.getProviders(),
        reishiApi.getAuthStatus().catch(() => null),
        reishiApi.getColabAuthStatus().catch(() => null),
        reishiApi.getLightningAuthStatus().catch(() => null),
        reishiApi.getRemoteHosts().catch(() => null),
        reishiApi.getNotificationStatus().catch(() => null),
      ]);
      setConnectors(connRes);
      setProviders(provRes);
      setAuthStatus(authRes);
      setColabAuth(colabRes);
      setLightningAuth(lightningRes);
      setRemoteHostsData(remoteHostsRes);
      setNotificationStatus(notifRes);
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
      if (lightningRes?.authenticated) {
        setLightningOAuthPolling(false);
        setLightningOAuthUrl(null);
        setLightningOAuthError(null);
      } else if (lightningRes?.oauth_flow_state === 'pending_consent') {
        if (lightningRes.oauth_auth_url) {
          setLightningOAuthUrl(lightningRes.oauth_auth_url);
        }
        setLightningOAuthPolling(true);
      }
    } catch (err) {
      setInfraError(err instanceof Error ? err.message : String(err));
    } finally {
      setInfraLoading(false);
    }
  }, []);

  const handleTestNotificationWebhook = async () => {
    setTestingWebhook(true);
    setWebhookTestError(null);
    setWebhookTestResult(null);
    try {
      const res = await reishiApi.testNotificationWebhook({
        title: 'ReiShI Webhook Connectivity Test',
        message: 'Test push notification triggered from ReiShI Web UI.',
      });
      setWebhookTestResult(res);
    } catch (err) {
      setWebhookTestError(err instanceof Error ? err.message : String(err));
    } finally {
      setTestingWebhook(false);
    }
  };

  const handleProbeRemoteHost = async (hostId: string) => {
    setProbingHostId(hostId);
    setProbeErrors((prev) => {
      const next = { ...prev };
      delete next[hostId];
      return next;
    });
    try {
      const res = await reishiApi.probeRemoteHost(hostId);
      setProbeResults((prev) => ({ ...prev, [hostId]: res }));
    } catch (err) {
      setProbeErrors((prev) => ({
        ...prev,
        [hostId]: err instanceof Error ? err.message : String(err),
      }));
    } finally {
      setProbingHostId((cur) => (cur === hostId ? null : cur));
    }
  };

  const handleStartColabOAuth = async () => {
    setColabOAuthStarting(true);
    setColabOAuthError(null);
    try {
      const res = await reishiApi.startColabOAuth();
      if (res.already_authenticated || res.state === 'authenticated') {
        setColabOAuthPolling(false);
        setColabOAuthUrl(null);
        const refreshed = await reishiApi.getColabAuthStatus({ fresh: true }).catch(() => null);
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
        const status = await reishiApi.getColabAuthStatus({ fresh: true });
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

  const handleStartLightningOAuth = async (forceRestart = false) => {
    setLightningOAuthStarting(true);
    setLightningOAuthError(null);
    try {
      const res = await reishiApi.startLightningOAuth(
        forceRestart ? { forceRestart: true } : undefined,
      );
      if (res.already_authenticated || res.state === 'authenticated') {
        setLightningOAuthPolling(false);
        setLightningOAuthUrl(null);
        setLightningOAuthCode('');
        const refreshed = await reishiApi.getLightningAuthStatus({ fresh: true }).catch(() => null);
        if (refreshed) {
          setLightningAuth(refreshed);
        } else {
          setLightningAuth((prev) => ({
            cli_installed: prev?.cli_installed ?? true,
            cli_path: prev?.cli_path ?? null,
            cli_version: prev?.cli_version ?? null,
            authenticated: true,
            auth_source: prev?.auth_source ?? 'keychain',
            username: res.username ?? prev?.username ?? null,
            email: res.email ?? prev?.email ?? null,
            user_id: prev?.user_id ?? null,
            teamspace: prev?.teamspace ?? null,
            keychain_backed: prev?.keychain_backed ?? true,
            expires_at: prev?.expires_at ?? null,
            oauth_flow_state: 'authenticated',
            oauth_auth_url: null,
            needs_return_code: false,
            detail: res.detail,
          }));
        }
      } else if (res.state === 'pending_consent') {
        setLightningOAuthUrl(res.auth_url);
        setLightningOAuthPolling(true);
        setLightningAuth((prev) =>
          prev
            ? {
                ...prev,
                oauth_flow_state: 'pending_consent',
                oauth_auth_url: res.auth_url,
                needs_return_code: res.needs_return_code ?? true,
                detail: res.detail,
              }
            : prev,
        );
      } else {
        setLightningOAuthPolling(false);
        setLightningOAuthError(res.detail || 'Failed to start Lightning.ai OAuth flow.');
      }
    } catch (err) {
      setLightningOAuthPolling(false);
      setLightningOAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      setLightningOAuthStarting(false);
    }
  };

  const handleCompleteLightningOAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = lightningOAuthCode.trim();
    if (!cleaned) return;
    setLightningOAuthSubmitting(true);
    setLightningOAuthError(null);
    try {
      const status = await reishiApi.completeLightningOAuth(cleaned);
      setLightningAuth(status);
      if (status.authenticated || status.oauth_flow_state === 'authenticated') {
        setLightningOAuthPolling(false);
        setLightningOAuthUrl(null);
        setLightningOAuthCode('');
      } else {
        if (status.oauth_auth_url) {
          setLightningOAuthUrl(status.oauth_auth_url);
        }
        setLightningOAuthError(
          status.detail || 'Code was not accepted. Check the code or click New Link to retry.',
        );
      }
    } catch (err) {
      setLightningOAuthError(err instanceof Error ? err.message : String(err));
    } finally {
      setLightningOAuthSubmitting(false);
    }
  };

  useEffect(() => {
    if (!lightningOAuthPolling) return;
    let cancelled = false;
    let inFlight = false;

    const pollOnce = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      try {
        const status = await reishiApi.getLightningAuthStatus({ fresh: true });
        if (cancelled) return;
        setLightningAuth(status);
        if (status.oauth_auth_url) {
          setLightningOAuthUrl(status.oauth_auth_url);
        }
        if (status.authenticated || status.oauth_flow_state === 'authenticated') {
          setLightningOAuthPolling(false);
          setLightningOAuthUrl(null);
          setLightningOAuthError(null);
        } else if (status.oauth_flow_state === 'error') {
          setLightningOAuthPolling(false);
          setLightningOAuthError(status.detail || 'Lightning.ai OAuth flow failed.');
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
  }, [lightningOAuthPolling]);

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
      {(authStatus || colabAuth || lightningAuth) && (
        <div className="telemetry-panel p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <KeyRound className="h-4 w-4 text-amber-400" />
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Authentication &amp; OAuth Credential Discovery
                </h2>
                <p className="text-[11px] text-slate-400">
                  Auto-discovers GitHub CLI OAuth (`gh`), Hugging Face CLI tokens, Google Colab &amp; Lightning.ai OS keychain OAuth, and local 0600 secrets (values never leave the host).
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

          {/* Lightning.ai OAuth (OS Keychain) Card */}
          <div
            data-testid="lightning-oauth-card"
            className="mt-3 rounded-lg border border-white/[0.08] bg-[#040507] p-3 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                <Zap className="h-4 w-4 shrink-0 text-amber-400" />
                <span className="truncate font-mono font-semibold text-slate-100">
                  Lightning.ai OAuth (OS Keychain)
                </span>
                {lightningAuth?.authenticated ? (
                  <Badge tone="emerald" className="max-w-full overflow-hidden">
                    <span
                      className="truncate"
                      title={`Connected: ${lightningAuth.email ?? lightningAuth.username ?? 'Lightning account'}${
                        lightningAuth.auth_source === 'api_key'
                          ? ' (API Key)'
                          : lightningAuth.keychain_backed ||
                              lightningAuth.auth_source === 'keychain'
                            ? ' (OS keychain)'
                            : ''
                      }`}
                    >
                      ✓ Connected:{' '}
                      {lightningAuth.email ?? lightningAuth.username ?? 'Lightning account'}
                      {lightningAuth.auth_source === 'api_key'
                        ? ' (API Key)'
                        : lightningAuth.keychain_backed ||
                            lightningAuth.auth_source === 'keychain'
                          ? ' (OS keychain)'
                          : ''}
                    </span>
                  </Badge>
                ) : lightningOAuthPolling ||
                  lightningAuth?.oauth_flow_state === 'pending_consent' ? (
                  <Badge tone="cyan" className="max-w-full overflow-hidden">
                    <span className="truncate">Pending OAuth consent…</span>
                  </Badge>
                ) : lightningAuth && !lightningAuth.cli_installed ? (
                  <Badge tone="amber" className="max-w-full overflow-hidden">
                    <span className="truncate">CLI missing</span>
                  </Badge>
                ) : lightningAuth ? (
                  <Badge tone="slate" className="max-w-full overflow-hidden">
                    <span className="truncate">Not connected</span>
                  </Badge>
                ) : (
                  <Badge tone="slate" className="max-w-full overflow-hidden">
                    <span className="truncate">Status unavailable</span>
                  </Badge>
                )}
                {lightningAuth?.teamspace && (
                  <Badge tone="violet" className="max-w-full overflow-hidden">
                    <span className="truncate" title={`teamspace: ${lightningAuth.teamspace}`}>
                      teamspace: {lightningAuth.teamspace}
                    </span>
                  </Badge>
                )}
                {lightningAuth?.cli_version && (
                  <span
                    title={`lightning ${lightningAuth.cli_version}`}
                    className="inline-flex min-w-0 max-w-full items-center truncate rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[10.5px] text-slate-400"
                  >
                    <span className="truncate">
                      v{lightningAuth.cli_version.replace(/^lightning\s+/i, '')}
                    </span>
                  </span>
                )}
              </div>

              <button
                type="button"
                onClick={() => void handleStartLightningOAuth()}
                disabled={
                  lightningOAuthStarting ||
                  (lightningAuth !== null && !lightningAuth.cli_installed)
                }
                className="telemetry-btn-subtle shrink-0"
              >
                <KeyRound className="h-3.5 w-3.5" />
                {lightningOAuthStarting
                  ? 'Starting OAuth…'
                  : lightningOAuthPolling
                    ? 'Waiting for OAuth…'
                    : lightningAuth?.authenticated
                      ? 'Reconnect Lightning.ai (OAuth)'
                      : 'Connect Lightning.ai (OAuth)'}
              </button>
            </div>

            {lightningAuth?.detail && (
              <div
                className="mt-1.5 min-w-0 truncate font-mono text-[10.5px] text-slate-400"
                title={lightningAuth.detail}
              >
                {lightningAuth.detail}
              </div>
            )}

            {lightningAuth && !lightningAuth.cli_installed && (
              <div
                data-testid="audit-lightning-install-hint"
                className="mt-2.5 flex min-w-0 flex-wrap items-center gap-2 rounded-lg border border-amber-400/25 bg-amber-500/[0.06] px-3 py-2 text-[11px] text-amber-200"
              >
                <span className="shrink-0 font-medium">Install Lightning CLI:</span>
                <code className="min-w-0 truncate rounded bg-black/50 px-2 py-0.5 font-mono text-[10.5px] text-amber-100">
                  curl -LsSf https://lightning.ai/cli/install.sh | sh
                </code>
              </div>
            )}

            {(lightningOAuthPolling ||
              lightningAuth?.oauth_flow_state === 'pending_consent' ||
              Boolean(lightningOAuthUrl || lightningAuth?.oauth_auth_url)) &&
              !lightningAuth?.authenticated && (
                <div
                  data-testid="audit-lightning-oauth-consent"
                  className="mt-2.5 space-y-2.5 rounded-lg border border-amber-400/30 bg-amber-500/[0.07] px-3 py-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="text-[11px] font-medium text-amber-200">
                        1. Authorize Lightning.ai in your browser, then paste the return code below — credentials save directly to OS keychain:
                      </div>
                      {(lightningOAuthUrl || lightningAuth?.oauth_auth_url) && (
                        <a
                          href={lightningOAuthUrl ?? lightningAuth?.oauth_auth_url ?? '#'}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="mt-0.5 inline-flex max-w-full items-center gap-1 break-all font-mono text-[11px] text-amber-300 underline decoration-amber-400/40 hover:text-white"
                        >
                          {lightningOAuthUrl ?? lightningAuth?.oauth_auth_url}
                          <ExternalLink className="h-3 w-3 shrink-0" />
                        </a>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      {lightningOAuthPolling && <Badge tone="cyan">Polling OS keychain…</Badge>}
                      <button
                        type="button"
                        onClick={() => void handleStartLightningOAuth(true)}
                        disabled={lightningOAuthStarting || lightningOAuthSubmitting}
                        className="rounded border border-amber-400/30 bg-black/40 px-2 py-1 font-mono text-[10.5px] text-amber-200 hover:bg-amber-400/15 disabled:opacity-50"
                      >
                        New Link
                      </button>
                    </div>
                  </div>
                  <form
                    onSubmit={(e) => void handleCompleteLightningOAuth(e)}
                    className="flex flex-wrap items-center gap-2"
                  >
                    <input
                      type="text"
                      value={lightningOAuthCode}
                      onChange={(e) => setLightningOAuthCode(e.target.value)}
                      placeholder="Paste return code from Lightning.ai…"
                      aria-label="Lightning.ai OAuth return code"
                      data-testid="lightning-oauth-code-input"
                      autoComplete="off"
                      spellCheck={false}
                      className="telemetry-input min-w-[220px] flex-1 font-mono text-xs"
                    />
                    <button
                      type="submit"
                      disabled={lightningOAuthSubmitting || !lightningOAuthCode.trim()}
                      data-testid="lightning-oauth-code-submit"
                      className="telemetry-btn-primary shrink-0"
                    >
                      {lightningOAuthSubmitting ? 'Verifying…' : 'Submit Return Code'}
                    </button>
                  </form>
                </div>
              )}

            {lightningOAuthError && (
              <div
                className="mt-2 min-w-0 truncate font-mono text-[11px] text-rose-300"
                title={lightningOAuthError}
              >
                {lightningOAuthError}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Push Notifications & Graduation PR Automation */}
      {notificationStatus && (
        <div
          data-testid="notifications-automation-card"
          className="telemetry-panel p-4"
        >
          <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
            <div className="flex min-w-0 items-center gap-2.5">
              <Bell className="h-4 w-4 shrink-0 text-[#93b4ff]" />
              <div className="min-w-0">
                <h2 className="text-sm font-medium tracking-tight text-white">
                  Push Notifications &amp; Graduation PR Automation
                </h2>
                <p className="text-[11px] text-slate-400">
                  Outbound Discord/Slack/generic webhook alerts and automated GitHub recipe graduation PRs.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => void handleTestNotificationWebhook()}
              disabled={testingWebhook}
              data-testid="send-test-webhook-btn"
              className="telemetry-btn-subtle shrink-0"
            >
              <Send className="h-3.5 w-3.5" />
              {testingWebhook ? 'Sending Test…' : 'Send Test Notification'}
            </button>
          </div>

          <div className="mb-3 flex flex-wrap items-center gap-1.5">
            <Badge tone={notificationStatus.enabled ? 'emerald' : 'slate'}>
              {notificationStatus.enabled ? 'Enabled' : 'Disabled'}
            </Badge>
            <Badge tone={notificationStatus.configured ? 'cyan' : 'amber'}>
              {notificationStatus.configured ? 'Configured' : 'Not configured'}
            </Badge>
            <Badge tone="blue">
              Format: {formatWebhookFormatLabel(notificationStatus.resolved_format)}
            </Badge>
            <Badge tone={notificationStatus.signing_configured ? 'emerald' : 'slate'}>
              {notificationStatus.signing_configured ? 'HMAC Signed' : 'HMAC Unsigned'}
            </Badge>
            <Badge tone="slate">env: {notificationStatus.webhook_url_env}</Badge>
          </div>

          <div className="grid gap-3 lg:grid-cols-2">
            {/* Webhook Endpoint & Event Triggers */}
            <div className="rounded-xl border border-white/[0.08] bg-[#040507] p-3.5 text-xs">
              <div className="prime-axis-kicker">WEBHOOK ENDPOINT &amp; TRIGGERS</div>
              <div className="mt-2 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-black/50 px-3 py-2 font-mono text-[11px]">
                  <span className="text-slate-500">Endpoint</span>
                  <span
                    className="min-w-0 truncate text-slate-200"
                    title={notificationStatus.endpoint_masked ?? undefined}
                  >
                    {notificationStatus.endpoint_masked ?? 'Not configured'}
                  </span>
                </div>

                <div>
                  <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-500">
                    Event Triggers
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {Array.from(
                      new Set([
                        ...CANONICAL_NOTIFICATION_EVENTS,
                        ...Object.keys(notificationStatus.events ?? {}),
                      ]),
                    ).map((eventKey) => {
                      const active = Boolean(notificationStatus.events?.[eventKey]);
                      return (
                        <Badge
                          key={eventKey}
                          tone={active ? 'emerald' : 'slate'}
                        >
                          {active && <CheckCircle2 className="h-3 w-3 shrink-0" />}
                          {eventKey}
                        </Badge>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>

            {/* GitHub Graduation PR Automation */}
            <div className="rounded-xl border border-white/[0.08] bg-[#040507] p-3.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="prime-axis-kicker">GITHUB GRADUATION PRs</span>
                <Badge
                  tone={
                    notificationStatus.github_auto_open_graduation_prs ? 'emerald' : 'slate'
                  }
                >
                  <GitPullRequest className="h-3 w-3 shrink-0" />
                  {notificationStatus.github_auto_open_graduation_prs
                    ? 'Auto-open ON'
                    : 'Auto-open OFF'}
                </Badge>
              </div>
              <div className="mt-2 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/[0.06] bg-black/50 px-3 py-2 font-mono text-[11px]">
                  <span className="text-slate-500">Target Recipe Repo</span>
                  <span
                    className="min-w-0 truncate text-slate-100"
                    title={notificationStatus.github_target_recipe_repo || undefined}
                  >
                    {notificationStatus.github_target_recipe_repo || 'Not configured'}
                  </span>
                </div>
                <p className="text-[11px] leading-relaxed text-slate-400">
                  Frontier promotions verified by the integrity linter can automatically open GitHub graduation PRs or be triggered manually from the Approvals Inbox.
                </p>
              </div>
            </div>
          </div>

          {webhookTestError && (
            <div
              data-testid="webhook-test-error"
              className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/30 px-3 py-2 font-mono text-[11px] text-rose-200"
            >
              Webhook test failed: {webhookTestError}
            </div>
          )}

          {webhookTestResult && (
            <div
              data-testid="webhook-test-result"
              className={`mt-3 rounded-lg border px-3.5 py-2.5 text-xs ${
                webhookTestResult.delivered
                  ? 'border-emerald-500/35 bg-emerald-500/[0.08] text-emerald-200'
                  : webhookTestResult.skipped_reason
                    ? 'border-amber-500/35 bg-amber-500/[0.08] text-amber-200'
                    : 'border-rose-500/35 bg-rose-950/30 text-rose-200'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold">
                    {webhookTestResult.delivered
                      ? `Delivered${webhookTestResult.status_code != null ? ` (HTTP ${webhookTestResult.status_code})` : ''}`
                      : webhookTestResult.skipped_reason
                        ? `Skipped: ${webhookTestResult.skipped_reason}`
                        : `Failed${webhookTestResult.error ? `: ${webhookTestResult.error}` : ''}`}
                  </span>
                  <Badge tone="slate">
                    {formatWebhookFormatLabel(webhookTestResult.format_used)}
                  </Badge>
                  {webhookTestResult.endpoint_masked && (
                    <span className="text-slate-300">{webhookTestResult.endpoint_masked}</span>
                  )}
                </div>
                <span className="text-[10px] text-slate-400 tabular-nums">
                  {formatTimestamp(webhookTestResult.sent_at)}
                </span>
              </div>
              {webhookTestResult.error && webhookTestResult.delivered === false && webhookTestResult.skipped_reason && (
                <div className="mt-1 font-mono text-[10.5px] text-rose-200">
                  {webhookTestResult.error}
                </div>
              )}
            </div>
          )}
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

      {/* Tailscale SSH & Accelerator Hosts */}
      <div data-testid="remote-ssh-hosts-panel" className="telemetry-panel p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <Terminal className="h-4 w-4 shrink-0 text-emerald-400" />
            <div className="min-w-0">
              <h2 className="truncate text-sm font-medium tracking-tight text-white">
                Tailscale SSH &amp; Accelerator Hosts
              </h2>
              <p className="truncate text-[11px] text-slate-400">
                Persistent remote accelerator nodes reached over Tailscale SSH with live kernel sessions and container runtimes.
              </p>
            </div>
          </div>
          {remoteHostsData && remoteHostsData.configured_hosts.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <Badge tone="cyan">
                {remoteHostsData.configured_hosts.length} host
                {remoteHostsData.configured_hosts.length === 1 ? '' : 's'}
              </Badge>
              <Badge tone={remoteHostsData.sessions.length > 0 ? 'emerald' : 'slate'}>
                {remoteHostsData.sessions.length} active session
                {remoteHostsData.sessions.length === 1 ? '' : 's'}
              </Badge>
            </div>
          )}
        </div>

        {!remoteHostsData || remoteHostsData.configured_hosts.length === 0 ? (
          <EmptyState
            title="No Tailscale SSH Hosts Configured"
            description="Add [connectors.ssh_hosts.<id>] entries in config/reishi.toml to probe Tenstorrent, NVIDIA, or CPU hosts and launch live SSH notebooks."
          />
        ) : (
          <div className="space-y-3">
            {remoteHostsData.configured_hosts.map((host) => {
              const probe = probeResults[host.host_id];
              const probeError = probeErrors[host.host_id];
              const isProbing = probingHostId === host.host_id;
              const hostSessions = remoteHostsData.sessions.filter(
                (s) => s.host_id === host.host_id,
              );
              const activeSessionCount = Math.max(
                hostSessions.length,
                probe?.active_sessions.length ?? 0,
              );

              const cpuRamParts: string[] = [];
              if (probe?.cpu_cores != null) {
                cpuRamParts.push(`${probe.cpu_cores} cores`);
              }
              if (probe?.ram_available_gb != null && probe?.ram_total_gb != null) {
                cpuRamParts.push(
                  `${formatGbValue(probe.ram_available_gb)} / ${formatGbValue(probe.ram_total_gb)} GB free`,
                );
              } else if (probe?.ram_total_gb != null) {
                cpuRamParts.push(`${formatGbValue(probe.ram_total_gb)} GB RAM`);
              }
              const cpuRamSummary = cpuRamParts.length > 0 ? cpuRamParts.join(' · ') : '—';

              const storageSummary =
                probe?.disk_free_gb != null && probe?.disk_total_gb != null
                  ? `${formatGbValue(probe.disk_free_gb)} / ${formatGbValue(probe.disk_total_gb)} GB free`
                  : probe?.disk_free_gb != null
                    ? `${formatGbValue(probe.disk_free_gb)} GB free`
                    : '—';

              const effectiveDockerImage = probe?.docker_image ?? host.docker_image;
              const isTenstorrentHost = Boolean(
                (effectiveDockerImage ?? '').toLowerCase().includes('tt-metalium') ||
                  (probe?.accelerator_family ?? host.accelerator_family)
                    .toLowerCase()
                    .includes('tenstorrent') ||
                  (probe?.tenstorrent_telemetry.length ?? 0) > 0 ||
                  (probe?.tenstorrent_devices.length ?? 0) > 0,
              );

              return (
                <div
                  key={host.host_id}
                  data-testid={`remote-host-card-${host.host_id}`}
                  className="rounded-xl border border-white/[0.08] bg-[#040507] p-3.5 text-xs"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        <span className="truncate font-mono text-xs font-semibold text-white">
                          {host.host_id}
                        </span>
                        {host.label && host.label !== host.host_id && (
                          <span className="truncate text-[11px] text-slate-400" title={host.label}>
                            {host.label}
                          </span>
                        )}
                        <Badge tone="emerald" className="max-w-full overflow-hidden">
                          <Cpu className="h-3 w-3 shrink-0" />
                          <span className="truncate" title={host.hardware_sku}>
                            {host.hardware_sku}
                          </span>
                        </Badge>
                        <Badge tone={host.default_runtime_mode === 'docker' ? 'cyan' : 'slate'}>
                          {host.default_runtime_mode}
                        </Badge>
                        <Badge tone={activeSessionCount > 0 ? 'emerald' : 'slate'}>
                          {activeSessionCount} active session{activeSessionCount === 1 ? '' : 's'}
                        </Badge>
                        {probe && (
                          <Badge tone={probe.reachable ? 'emerald' : 'rose'}>
                            {probe.reachable
                              ? `reachable${probe.latency_ms != null ? ` · ${Math.round(probe.latency_ms)} ms` : ''}`
                              : 'unreachable'}
                          </Badge>
                        )}
                      </div>

                      <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-slate-400">
                        <span className="truncate" title={host.ssh_target}>
                          {host.ssh_target}
                          {host.port && host.port !== 22 ? `:${host.port}` : ''}
                        </span>
                        {host.docker_image && (
                          <span
                            className="min-w-0 max-w-full truncate text-slate-500"
                            title={host.docker_image}
                          >
                            image: {host.docker_image}
                          </span>
                        )}
                      </div>
                    </div>

                    <button
                      type="button"
                      disabled={isProbing}
                      onClick={() => void handleProbeRemoteHost(host.host_id)}
                      className="telemetry-btn-subtle shrink-0"
                    >
                      <RefreshCw className={`h-3.5 w-3.5 ${isProbing ? 'animate-spin' : ''}`} />
                      {isProbing ? 'Probing…' : 'Probe Host'}
                    </button>
                  </div>

                  {probeError && (
                    <div className="mt-2.5 rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 font-mono text-[11px] text-rose-200">
                      {probeError}
                    </div>
                  )}

                  {probe && (
                    <div
                      data-testid={`remote-host-probe-${host.host_id}`}
                      className="mt-3 space-y-2.5 border-t border-white/[0.07] pt-3"
                    >
                      {!probe.reachable && (
                        <div className="rounded-lg border border-rose-500/30 bg-rose-950/25 px-3 py-2 font-mono text-[11px] text-rose-200">
                          {probe.detail || 'Remote SSH host probe failed.'}
                        </div>
                      )}

                      <div className="grid gap-2.5 sm:grid-cols-3">
                        <div className="telemetry-kpi-card min-w-0 p-2.5">
                          <div className="font-mono text-[10px] uppercase text-slate-500">
                            Tailscale IP &amp; Hostname
                          </div>
                          <div
                            className="mt-1 truncate font-mono text-xs font-semibold text-white tabular-nums"
                            title={probe.tailscale_ip ?? undefined}
                          >
                            {probe.tailscale_ip ?? '—'}
                          </div>
                          <div
                            className="mt-0.5 truncate font-mono text-[10.5px] text-slate-400"
                            title={
                              [probe.hostname, probe.os_pretty].filter(Boolean).join(' · ') ||
                              undefined
                            }
                          >
                            {probe.hostname ?? host.ssh_target}
                            {probe.os_pretty ? ` · ${probe.os_pretty}` : ''}
                          </div>
                        </div>

                        <div className="telemetry-kpi-card min-w-0 p-2.5">
                          <div className="font-mono text-[10px] uppercase text-slate-500">
                            CPU &amp; RAM
                          </div>
                          <div
                            className="mt-1 truncate font-mono text-xs font-semibold text-white tabular-nums"
                            title={cpuRamSummary}
                          >
                            {cpuRamSummary}
                          </div>
                          <div
                            className="mt-0.5 truncate font-mono text-[10.5px] text-slate-400"
                            title={probe.cpu_model ?? undefined}
                          >
                            {probe.cpu_model ?? (probe.kernel ? `kernel ${probe.kernel}` : 'Host CPU')}
                          </div>
                        </div>

                        <div className="telemetry-kpi-card min-w-0 p-2.5">
                          <div className="font-mono text-[10px] uppercase text-slate-500">
                            Storage
                          </div>
                          <div
                            className="mt-1 truncate font-mono text-xs font-semibold text-white tabular-nums"
                            title={storageSummary}
                          >
                            {storageSummary}
                          </div>
                          <div
                            className="mt-0.5 truncate font-mono text-[10.5px] text-slate-400"
                            title={probe.kernel ?? host.work_dir}
                          >
                            {probe.kernel ? `kernel ${probe.kernel}` : host.work_dir}
                          </div>
                        </div>
                      </div>

                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        {probe.tenstorrent_telemetry.map((dev) => {
                          const labelText = formatTenstorrentTelemetryBadge(
                            probe.tenstorrent_driver,
                            dev,
                            probe.tenstorrent_telemetry.length,
                          );
                          return (
                            <Badge
                              key={`${host.host_id}-tt-${dev.device_index}`}
                              tone="violet"
                              className="max-w-full overflow-hidden"
                            >
                              <Cpu className="h-3 w-3 shrink-0" />
                              <span className="truncate" title={labelText}>
                                {labelText}
                              </span>
                            </Badge>
                          );
                        })}

                        {probe.tenstorrent_telemetry.length === 0 &&
                          probe.tenstorrent_devices.length > 0 && (
                            <Badge tone="violet" className="max-w-full overflow-hidden">
                              <Cpu className="h-3 w-3 shrink-0" />
                              <span className="truncate">
                                {probe.tenstorrent_driver
                                  ? `TT-KMD ${probe.tenstorrent_driver} · `
                                  : ''}
                                {probe.tenstorrent_devices.join(', ')}
                              </span>
                            </Badge>
                          )}

                        {probe.docker_available && probe.docker_image_present ? (
                          <Badge tone="emerald">
                            {isTenstorrentHost ? 'tt-metalium Docker Ready' : 'Docker Image Ready'}
                          </Badge>
                        ) : probe.docker_available && effectiveDockerImage ? (
                          <Badge tone="amber">Docker Ready (Image Missing)</Badge>
                        ) : null}

                        {probe.nvidia_gpus.map((gpu, gpuIdx) => (
                          <Badge
                            key={`${host.host_id}-nv-${gpuIdx}`}
                            tone="emerald"
                            className="max-w-full overflow-hidden"
                          >
                            <Cpu className="h-3 w-3 shrink-0" />
                            <span className="truncate" title={gpu}>
                              {gpu}
                            </span>
                          </Badge>
                        ))}
                      </div>

                      {probe.reachable && probe.detail && (
                        <div
                          className="truncate font-mono text-[10.5px] text-slate-500"
                          title={probe.detail}
                        >
                          {probe.detail}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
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
