import { useCallback, useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  Cloud,
  Copy,
  Cpu,
  ExternalLink,
  KeyRound,
  Play,
  Plus,
  Radio,
  RotateCw,
  Server,
  Square,
  Terminal,
  Zap,
} from 'lucide-react';
import { reishiApi } from '../api/client';
import type {
  ColabAuthStatus,
  ColabSessionItem,
  ColabSessionListResponse,
  LightningAuthStatus,
  LightningStudioItem,
  LightningStudioListResponse,
  NotebookCell,
  NotebookDetail,
  NotebookExecuteResult,
  NotebookGatewayStatus,
  NotebookItem,
  NotebooksResponse,
  RemoteHostConfigItem,
  RemoteHostListResponse,
  RemoteRuntimeModeOption,
  RemoteSessionItem,
} from '../api/types';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { Badge } from '../components/StatusBadges';

interface NotebooksViewProps {
  refreshToken: number;
}

type ColabAcceleratorOption =
  | 'CPU'
  | 'T4'
  | 'L4'
  | 'G4'
  | 'A100'
  | 'H100'
  | 'TPU v5e1'
  | 'TPU v6e1';

const COLAB_ACCELERATORS: readonly ColabAcceleratorOption[] = [
  'CPU',
  'T4',
  'L4',
  'G4',
  'A100',
  'H100',
  'TPU v5e1',
  'TPU v6e1',
] as const;

type LightningMachineOption =
  | 'CPU'
  | 'T4'
  | 'L4'
  | 'L40S'
  | 'A100'
  | 'H100'
  | 'H200'
  | 'B200'
  | 'RTXP_6000'
  | 'L4_X_4'
  | 'A100_X_4'
  | 'H100_X_8';

const LIGHTNING_MACHINES: readonly LightningMachineOption[] = [
  'CPU',
  'T4',
  'L4',
  'L40S',
  'A100',
  'H100',
  'H200',
  'B200',
  'RTXP_6000',
  'L4_X_4',
  'A100_X_4',
  'H100_X_8',
] as const;

function parseAcceleratorSelection(value: ColabAcceleratorOption): {
  gpu: string | null;
  tpu: string | null;
} {
  if (value === 'CPU') return { gpu: null, tpu: null };
  if (value === 'TPU v5e1') return { gpu: null, tpu: 'v5e1' };
  if (value === 'TPU v6e1') return { gpu: null, tpu: 'v6e1' };
  return { gpu: value, tpu: null };
}

interface ParsedCellOutput {
  kind: 'stdout' | 'stderr' | 'image_png' | 'text_plain' | 'error';
  content: string;
}

function normalizeNbText(raw: unknown): string {
  if (typeof raw === 'string') return raw;
  if (Array.isArray(raw)) return raw.map((part) => String(part ?? '')).join('');
  return '';
}

function parseCellOutputs(outputs: unknown[] | undefined): ParsedCellOutput[] {
  if (!Array.isArray(outputs) || outputs.length === 0) return [];
  const parsed: ParsedCellOutput[] = [];
  for (const raw of outputs) {
    if (!raw || typeof raw !== 'object') continue;
    const obj = raw as Record<string, unknown>;
    const outputType = typeof obj.output_type === 'string' ? obj.output_type : '';
    if (outputType === 'stream') {
      const name = obj.name === 'stderr' ? 'stderr' : 'stdout';
      const text = normalizeNbText(obj.text);
      if (text) parsed.push({ kind: name, content: text });
    } else if (outputType === 'display_data' || outputType === 'execute_result') {
      const data =
        obj.data && typeof obj.data === 'object' ? (obj.data as Record<string, unknown>) : null;
      if (!data) continue;
      const pngB64 = normalizeNbText(data['image/png']).replace(/\s+/g, '');
      if (pngB64) {
        parsed.push({ kind: 'image_png', content: pngB64 });
      } else {
        const plain = normalizeNbText(data['text/plain']);
        if (plain) parsed.push({ kind: 'text_plain', content: plain });
      }
    } else if (outputType === 'error') {
      const ename = typeof obj.ename === 'string' ? obj.ename : 'Error';
      const evalue = typeof obj.evalue === 'string' ? obj.evalue : '';
      const traceback = Array.isArray(obj.traceback)
        ? obj.traceback.map((line) => String(line ?? '')).join('\n')
        : `${ename}${evalue ? `: ${evalue}` : ''}`;
      if (traceback) parsed.push({ kind: 'error', content: traceback });
    }
  }
  return parsed;
}

function mergeColabSession(
  existing: ColabSessionItem[],
  item: ColabSessionItem,
): ColabSessionItem[] {
  const idx = existing.findIndex((s) => s.session_name === item.session_name);
  if (idx === -1) return [item, ...existing];
  const next = [...existing];
  next[idx] = { ...existing[idx], ...item };
  return next;
}

function mergeRemoteSession(
  existing: RemoteSessionItem[],
  item: RemoteSessionItem,
): RemoteSessionItem[] {
  const idx = existing.findIndex(
    (s) => s.host_id === item.host_id && s.session_name === item.session_name,
  );
  if (idx === -1) return [item, ...existing];
  const next = [...existing];
  next[idx] = { ...existing[idx], ...item };
  return next;
}

function mergeLightningStudio(
  existing: LightningStudioItem[],
  item: LightningStudioItem,
): LightningStudioItem[] {
  const idx = existing.findIndex((s) => s.studio_name === item.studio_name);
  if (idx === -1) return [item, ...existing];
  const next = [...existing];
  next[idx] = { ...existing[idx], ...item };
  return next;
}

function parseLightningKernelTarget(kernelTarget: string | undefined): string | null {
  if (!kernelTarget || !kernelTarget.startsWith('lightning:')) return null;
  const studioName = kernelTarget.slice('lightning:'.length).trim();
  return studioName || null;
}

function parseSshKernelTarget(
  kernelTarget: string | undefined,
): { hostId: string; sessionName: string } | null {
  if (!kernelTarget || !kernelTarget.startsWith('ssh:')) return null;
  const rest = kernelTarget.slice('ssh:'.length);
  const sep = rest.indexOf(':');
  if (sep <= 0 || sep === rest.length - 1) return null;
  const hostId = rest.slice(0, sep).trim();
  const sessionName = rest.slice(sep + 1).trim();
  if (!hostId || !sessionName) return null;
  return { hostId, sessionName };
}

function formatRemoteRuntimePill(
  runtimeMode: string | undefined,
  dockerImage: string | null | undefined,
): string {
  if (runtimeMode === 'docker') {
    if (dockerImage && dockerImage.trim() !== '') {
      if (dockerImage.toLowerCase().includes('tt-metalium')) {
        return 'Docker: tt-metalium';
      }
      const withoutDigest = dockerImage.split('@')[0] ?? dockerImage;
      const lastSegment = withoutDigest.split('/').pop() ?? withoutDigest;
      const imageName = lastSegment.split(':')[0] ?? lastSegment;
      return `Docker: ${imageName || dockerImage}`;
    }
    return 'Docker: accelerator';
  }
  return 'Host Python';
}

export function NotebooksView({ refreshToken }: NotebooksViewProps) {
  const [notebooks, setNotebooks] = useState<NotebookItem[]>(
    () => reishiApi.peekCache<NotebooksResponse>('/api/notebooks')?.items ?? [],
  );
  const [gateway, setGateway] = useState<NotebookGatewayStatus | null>(() =>
    reishiApi.peekCache<NotebookGatewayStatus>('/api/notebooks/gateway-status'),
  );
  const [selectedId, setSelectedId] = useState<string | null>(
    () => reishiApi.peekCache<NotebooksResponse>('/api/notebooks')?.items[0]?.notebook_id ?? null,
  );
  const [detail, setDetail] = useState<NotebookDetail | null>(() => {
    const firstId =
      reishiApi.peekCache<NotebooksResponse>('/api/notebooks')?.items[0]?.notebook_id;
    if (!firstId) return null;
    return reishiApi.peekCache<NotebookDetail>(`/api/notebooks/${encodeURIComponent(firstId)}`);
  });
  const [cellSources, setCellSources] = useState<string[]>(() => {
    const firstId =
      reishiApi.peekCache<NotebooksResponse>('/api/notebooks')?.items[0]?.notebook_id;
    if (!firstId) return [];
    const cachedDetail = reishiApi.peekCache<NotebookDetail>(
      `/api/notebooks/${encodeURIComponent(firstId)}`,
    );
    return cachedDetail ? cachedDetail.cells.map((c) => c.source) : [];
  });
  const [cellResults, setCellResults] = useState<Record<number, NotebookExecuteResult>>({});
  const [runningCell, setRunningCell] = useState<number | null>(null);

  const [loading, setLoading] = useState<boolean>(
    () => reishiApi.peekCache<NotebooksResponse>('/api/notebooks') === null,
  );
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Create notebook form
  const [showCreate, setShowCreate] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const [newKernel, setNewKernel] = useState('local_jupyter');
  const [creating, setCreating] = useState(false);

  // Google Colab OAuth & Runtime state
  const [colabAuth, setColabAuth] = useState<ColabAuthStatus | null>(() =>
    reishiApi.peekCache<ColabAuthStatus>('/api/colab/auth/status'),
  );
  const [colabSessions, setColabSessions] = useState<ColabSessionItem[]>(
    () => reishiApi.peekCache<ColabSessionListResponse>('/api/colab/sessions')?.sessions ?? [],
  );
  const [colabSessionsUsage, setColabSessionsUsage] = useState<string | null>(
    () => reishiApi.peekCache<ColabSessionListResponse>('/api/colab/sessions')?.usage_summary ?? null,
  );
  const [colabOAuthStarting, setColabOAuthStarting] = useState(false);
  const [colabOAuthPolling, setColabOAuthPolling] = useState(false);
  const [colabOAuthUrl, setColabOAuthUrl] = useState<string | null>(null);
  const [colabOAuthError, setColabOAuthError] = useState<string | null>(null);

  // Launch Colab Runtime inline panel
  const [showLaunchColab, setShowLaunchColab] = useState(false);
  const [colabSessionName, setColabSessionName] = useState('reishi-colab-1');
  const [colabAccelerator, setColabAccelerator] = useState<ColabAcceleratorOption>('T4');
  const [colabHighMem, setColabHighMem] = useState(false);
  const [colabConfigureSsh, setColabConfigureSsh] = useState(true);
  const [launchingColab, setLaunchingColab] = useState(false);
  const [colabLaunchError, setColabLaunchError] = useState<string | null>(null);

  // Lightning.ai Studios OAuth & Runtime state
  const [lightningAuth, setLightningAuth] = useState<LightningAuthStatus | null>(() =>
    reishiApi.peekCache<LightningAuthStatus>('/api/lightning/auth/status'),
  );
  const [lightningStudios, setLightningStudios] = useState<LightningStudioItem[]>(
    () => reishiApi.peekCache<LightningStudioListResponse>('/api/lightning/studios')?.studios ?? [],
  );
  const [lightningOAuthStarting, setLightningOAuthStarting] = useState(false);
  const [lightningOAuthPolling, setLightningOAuthPolling] = useState(false);
  const [lightningOAuthUrl, setLightningOAuthUrl] = useState<string | null>(null);
  const [lightningOAuthCode, setLightningOAuthCode] = useState('');
  const [lightningOAuthSubmitting, setLightningOAuthSubmitting] = useState(false);
  const [lightningOAuthError, setLightningOAuthError] = useState<string | null>(null);

  // Launch Lightning Studio inline panel
  const [showLaunchLightning, setShowLaunchLightning] = useState(false);
  const [lightningStudioName, setLightningStudioName] = useState('reishi-lightning-1');
  const [lightningMachine, setLightningMachine] = useState<string>('L4');
  const [lightningTeamspace, setLightningTeamspace] = useState('');
  const [lightningInterruptible, setLightningInterruptible] = useState(false);
  const [lightningConfigureSsh, setLightningConfigureSsh] = useState(true);
  const [launchingLightning, setLaunchingLightning] = useState(false);
  const [lightningLaunchError, setLightningLaunchError] = useState<string | null>(null);

  // Active Lightning Studio strip actions
  const [switchMachineTarget, setSwitchMachineTarget] = useState<string>('H100');
  const [switchingLightningMachine, setSwitchingLightningMachine] = useState(false);
  const [restartingLightningKernel, setRestartingLightningKernel] = useState(false);
  const [stoppingLightningStudio, setStoppingLightningStudio] = useState(false);
  const [lightningActionNotice, setLightningActionNotice] = useState<string | null>(null);

  // Tailscale SSH / Remote Accelerator Host state
  const [remoteHosts, setRemoteHosts] = useState<RemoteHostConfigItem[]>(
    () => reishiApi.peekCache<RemoteHostListResponse>('/api/remote-hosts')?.configured_hosts ?? [],
  );
  const [remoteSessions, setRemoteSessions] = useState<RemoteSessionItem[]>(
    () => reishiApi.peekCache<RemoteHostListResponse>('/api/remote-hosts')?.sessions ?? [],
  );
  const [showLaunchSsh, setShowLaunchSsh] = useState(false);
  const [sshHostId, setSshHostId] = useState<string>(
    () =>
      reishiApi.peekCache<RemoteHostListResponse>('/api/remote-hosts')?.configured_hosts[0]
        ?.host_id ?? '',
  );
  const [sshSessionName, setSshSessionName] = useState('tt-research-1');
  const [sshRuntimeMode, setSshRuntimeMode] = useState<RemoteRuntimeModeOption>('auto');
  const [launchingSsh, setLaunchingSsh] = useState(false);
  const [sshLaunchError, setSshLaunchError] = useState<string | null>(null);
  const [restartingSshKernel, setRestartingSshKernel] = useState(false);
  const [stoppingSshRuntime, setStoppingSshRuntime] = useState(false);
  const [sshActionNotice, setSshActionNotice] = useState<string | null>(null);

  // Active Colab session strip & Live Follow
  const [liveFollow, setLiveFollow] = useState(false);
  const [restartingKernel, setRestartingKernel] = useState(false);
  const [stoppingRuntime, setStoppingRuntime] = useState(false);
  const [colabActionNotice, setColabActionNotice] = useState<string | null>(null);
  const [copiedSsh, setCopiedSsh] = useState(false);

  // Track cells edited or currently focused by the user so Live Follow never clobbers unsaved typing
  const dirtyCellsRef = useRef<Set<number>>(new Set());
  const focusedCellRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const refreshColabSessions = useCallback(async (ensureSession?: ColabSessionItem) => {
    const sessRes = await reishiApi.getColabSessions({ fresh: true }).catch(() => null);
    if (sessRes) {
      setColabSessionsUsage(sessRes.usage_summary);
      let nextSessions = sessRes.sessions;
      if (ensureSession) {
        nextSessions = mergeColabSession(nextSessions, ensureSession);
      }
      setColabSessions(nextSessions);
    } else if (ensureSession) {
      setColabSessions((prev) => mergeColabSession(prev, ensureSession));
    }
  }, []);

  const refreshRemoteHosts = useCallback(async (ensureSession?: RemoteSessionItem) => {
    const remoteRes = await reishiApi.getRemoteHosts().catch(() => null);
    if (remoteRes) {
      setRemoteHosts(remoteRes.configured_hosts);
      setSshHostId((prev) => {
        if (prev && remoteRes.configured_hosts.some((h) => h.host_id === prev)) return prev;
        return remoteRes.configured_hosts[0]?.host_id ?? '';
      });
      setRemoteSessions(
        ensureSession
          ? mergeRemoteSession(remoteRes.sessions, ensureSession)
          : remoteRes.sessions,
      );
    } else if (ensureSession) {
      setRemoteSessions((prev) => mergeRemoteSession(prev, ensureSession));
    }
  }, []);

  const refreshLightningStudios = useCallback(async (ensureStudio?: LightningStudioItem) => {
    const res = await reishiApi.getLightningStudios(undefined, { fresh: true }).catch(() => null);
    if (res) {
      const nextStudios = ensureStudio
        ? mergeLightningStudio(res.studios, ensureStudio)
        : res.studios;
      setLightningStudios(nextStudios);
    } else if (ensureStudio) {
      setLightningStudios((prev) => mergeLightningStudio(prev, ensureStudio));
    }
  }, []);

  const fetchListAndGateway = useCallback(
    async (
      preferredNotebookId?: string,
      ensureSession?: ColabSessionItem,
      ensureRemoteSession?: RemoteSessionItem,
      ensureLightningStudio?: LightningStudioItem,
    ) => {
      if (reishiApi.peekCache<NotebooksResponse>('/api/notebooks') === null) {
        setLoading(true);
      }
      setError(null);
      try {
        const [
          nbRes,
          gwRes,
          colabAuthRes,
          colabSessRes,
          remoteHostsRes,
          lightningAuthRes,
          lightningStudiosRes,
        ] = await Promise.all([
          reishiApi.getNotebooks(),
          reishiApi.getNotebookGatewayStatus().catch(() => null),
          reishiApi.getColabAuthStatus().catch(() => null),
          reishiApi.getColabSessions().catch(() => null),
          reishiApi.getRemoteHosts().catch(() => null),
          reishiApi.getLightningAuthStatus().catch(() => null),
          reishiApi.getLightningStudios().catch(() => null),
        ]);
        setNotebooks(nbRes.items);
        if (gwRes) setGateway(gwRes);
        if (colabAuthRes) {
          setColabAuth(colabAuthRes);
          if (colabAuthRes.authenticated) {
            setColabOAuthPolling(false);
            setColabOAuthUrl(null);
            setColabOAuthError(null);
          } else if (colabAuthRes.oauth_flow_state === 'pending_consent') {
            if (colabAuthRes.oauth_auth_url) {
              setColabOAuthUrl(colabAuthRes.oauth_auth_url);
            }
            setColabOAuthPolling(true);
          }
        }
        if (colabSessRes) {
          setColabSessionsUsage(colabSessRes.usage_summary);
          setColabSessions(
            ensureSession
              ? mergeColabSession(colabSessRes.sessions, ensureSession)
              : colabSessRes.sessions,
          );
        } else if (ensureSession) {
          setColabSessions((prev) => mergeColabSession(prev, ensureSession));
        }
        if (remoteHostsRes) {
          setRemoteHosts(remoteHostsRes.configured_hosts);
          setSshHostId((prev) => {
            if (prev && remoteHostsRes.configured_hosts.some((h) => h.host_id === prev)) {
              return prev;
            }
            return remoteHostsRes.configured_hosts[0]?.host_id ?? '';
          });
          setRemoteSessions(
            ensureRemoteSession
              ? mergeRemoteSession(remoteHostsRes.sessions, ensureRemoteSession)
              : remoteHostsRes.sessions,
          );
        } else if (ensureRemoteSession) {
          setRemoteSessions((prev) => mergeRemoteSession(prev, ensureRemoteSession));
        }
        if (lightningAuthRes) {
          setLightningAuth(lightningAuthRes);
          if (lightningAuthRes.authenticated) {
            setLightningOAuthPolling(false);
            setLightningOAuthUrl(null);
            setLightningOAuthError(null);
          } else if (lightningAuthRes.oauth_flow_state === 'pending_consent') {
            if (lightningAuthRes.oauth_auth_url) {
              setLightningOAuthUrl(lightningAuthRes.oauth_auth_url);
            }
            setLightningOAuthPolling(true);
          }
        }
        if (lightningStudiosRes) {
          setLightningStudios(
            ensureLightningStudio
              ? mergeLightningStudio(lightningStudiosRes.studios, ensureLightningStudio)
              : lightningStudiosRes.studios,
          );
        } else if (ensureLightningStudio) {
          setLightningStudios((prev) => mergeLightningStudio(prev, ensureLightningStudio));
        }
        setSelectedId((prev) => {
          if (
            preferredNotebookId &&
            nbRes.items.some((n) => n.notebook_id === preferredNotebookId)
          ) {
            return preferredNotebookId;
          }
          if (preferredNotebookId) return preferredNotebookId;
          if (prev && nbRes.items.some((n) => n.notebook_id === prev)) return prev;
          return nbRes.items[0]?.notebook_id ?? null;
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    void fetchListAndGateway();
  }, [fetchListAndGateway, refreshToken]);

  const fetchDetail = useCallback(async (notebookId: string) => {
    const cacheKey = `/api/notebooks/${encodeURIComponent(notebookId)}`;
    const cachedDetail = reishiApi.peekCache<NotebookDetail>(cacheKey);
    if (cachedDetail) {
      setDetail(cachedDetail);
      setCellSources(cachedDetail.cells.map((c) => c.source));
    } else {
      setDetailLoading(true);
    }
    setError(null);
    setColabActionNotice(null);
    setSshActionNotice(null);
    setLightningActionNotice(null);
    dirtyCellsRef.current.clear();
    focusedCellRef.current = null;
    try {
      const res = await reishiApi.getNotebook(notebookId);
      setDetail(res);
      setCellSources(res.cells.map((c) => c.source));
      setCellResults({});
      setLiveFollow(
        Boolean(
          res.kernel_target?.startsWith('colab:') ||
            res.kernel_target?.startsWith('ssh:') ||
            res.kernel_target?.startsWith('lightning:'),
        ),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setDetail(null);
      setLiveFollow(false);
    } finally {
      setDetailLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      setCellSources([]);
      setLiveFollow(false);
      return;
    }
    void fetchDetail(selectedId);
  }, [selectedId, fetchDetail]);

  // Poll Google Colab OAuth status until saved to OS keychain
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
          void refreshColabSessions();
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
  }, [colabOAuthPolling, refreshColabSessions]);

  // Poll Lightning.ai OAuth status until saved to OS keychain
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
          void refreshLightningStudios();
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
  }, [lightningOAuthPolling, refreshLightningStudios]);

  // Live Follow polling (every 2.5s) — appends new agent cells & outputs while preserving unsaved user edits
  useEffect(() => {
    if (!liveFollow || !selectedId || detail?.notebook_id !== selectedId) return;
    let cancelled = false;
    let inFlight = false;

    const pollNotebook = async () => {
      if (cancelled || inFlight) return;
      inFlight = true;
      try {
        const polled = await reishiApi.getNotebook(selectedId, { fresh: true });
        if (cancelled) return;

        setDetail((prevDetail) => {
          if (!prevDetail || prevDetail.notebook_id !== polled.notebook_id) return polled;
          if (polled.cells.length < prevDetail.cells.length) {
            const trailingLocalCells: NotebookCell[] = [];
            for (let i = polled.cells.length; i < prevDetail.cells.length; i += 1) {
              if (dirtyCellsRef.current.has(i) || focusedCellRef.current === i) {
                trailingLocalCells.push(prevDetail.cells[i]);
              }
            }
            if (trailingLocalCells.length > 0) {
              return { ...polled, cells: [...polled.cells, ...trailingLocalCells] };
            }
          }
          return polled;
        });

        setCellSources((prevSources) => {
          const merged = polled.cells.map((cell, idx) => {
            if (
              idx < prevSources.length &&
              (dirtyCellsRef.current.has(idx) || focusedCellRef.current === idx)
            ) {
              return prevSources[idx];
            }
            return cell.source;
          });
          if (polled.cells.length < prevSources.length) {
            for (let i = polled.cells.length; i < prevSources.length; i += 1) {
              if (dirtyCellsRef.current.has(i) || focusedCellRef.current === i) {
                merged.push(prevSources[i]);
              }
            }
          }
          return merged;
        });

        setNotebooks((prevList) =>
          prevList.map((item) =>
            item.notebook_id === polled.notebook_id
              ? { ...item, cell_count: polled.cells.length }
              : item,
          ),
        );
      } catch {
        // Ignore transient polling failures
      } finally {
        inFlight = false;
      }
    };

    const timer = window.setInterval(() => {
      void pollNotebook();
    }, 2500);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [liveFollow, selectedId, detail?.notebook_id]);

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
        void refreshColabSessions();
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

  const handleLaunchColabRuntime = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanedName = colabSessionName.trim();
    if (!cleanedName) return;
    setLaunchingColab(true);
    setColabLaunchError(null);
    setError(null);
    try {
      const { gpu, tpu } = parseAcceleratorSelection(colabAccelerator);
      const created = await reishiApi.startColabSession({
        session_name: cleanedName,
        gpu,
        tpu,
        high_mem: colabHighMem,
        configure_ssh: colabConfigureSsh,
        bootstrap_export_cell: true,
        create_notebook: true,
      });
      setShowLaunchColab(false);
      const targetNotebookId = created.notebook_id ?? undefined;
      await fetchListAndGateway(targetNotebookId, created);
      if (targetNotebookId) {
        if (targetNotebookId === selectedId) {
          await fetchDetail(targetNotebookId);
        } else {
          setSelectedId(targetNotebookId);
        }
        setLiveFollow(true);
      }
    } catch (err) {
      setColabLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingColab(false);
    }
  };

  const handleCopySshCommand = async (sshCommand: string) => {
    try {
      await navigator.clipboard?.writeText(sshCommand);
    } catch {
      // Clipboard may be unavailable in restricted contexts
    }
    setCopiedSsh(true);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedSsh(false);
    }, 1500);
  };

  const handleRestartColabKernel = async (sessionName: string) => {
    setRestartingKernel(true);
    setColabActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopColabSession(sessionName, {
        restart_only: true,
        remove_ssh_config: false,
      });
      setColabActionNotice(res.detail || `Kernel restarted for ${sessionName}.`);
      await refreshColabSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRestartingKernel(false);
    }
  };

  const handleStopColabRuntime = async (sessionName: string) => {
    setStoppingRuntime(true);
    setColabActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopColabSession(sessionName, {
        restart_only: false,
        remove_ssh_config: true,
      });
      setLiveFollow(false);
      setColabActionNotice(res.detail || `Runtime ${sessionName} stopped.`);
      setColabSessions((prev) => prev.filter((s) => s.session_name !== sessionName));
      await refreshColabSessions();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingRuntime(false);
    }
  };

  const handleLaunchSshRuntime = async (e: React.FormEvent) => {
    e.preventDefault();
    const targetHostId = sshHostId || remoteHosts[0]?.host_id || '';
    const cleanedName = sshSessionName.trim();
    if (!targetHostId || !cleanedName) return;
    setLaunchingSsh(true);
    setSshLaunchError(null);
    setError(null);
    try {
      const created = await reishiApi.startRemoteHostSession({
        host_id: targetHostId,
        session_name: cleanedName,
        runtime_mode: sshRuntimeMode,
        bootstrap_export_cell: true,
        create_notebook: true,
      });
      setShowLaunchSsh(false);
      const targetNotebookId = created.notebook_id ?? undefined;
      await fetchListAndGateway(targetNotebookId, undefined, created);
      if (targetNotebookId) {
        if (targetNotebookId === selectedId) {
          await fetchDetail(targetNotebookId);
        } else {
          setSelectedId(targetNotebookId);
        }
        setLiveFollow(true);
      }
    } catch (err) {
      setSshLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingSsh(false);
    }
  };

  const handleRestartSshKernel = async (hostId: string, sessionName: string) => {
    setRestartingSshKernel(true);
    setSshActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopRemoteHostSession(hostId, sessionName, {
        restart_only: true,
      });
      setSshActionNotice(res.detail || `Kernel restarted for ${hostId}:${sessionName}.`);
      await refreshRemoteHosts();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRestartingSshKernel(false);
    }
  };

  const handleStopSshRuntime = async (hostId: string, sessionName: string) => {
    setStoppingSshRuntime(true);
    setSshActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopRemoteHostSession(hostId, sessionName, {
        restart_only: false,
      });
      setLiveFollow(false);
      setSshActionNotice(res.detail || `Runtime ${hostId}:${sessionName} stopped.`);
      setRemoteSessions((prev) =>
        prev.filter((s) => !(s.host_id === hostId && s.session_name === sessionName)),
      );
      await refreshRemoteHosts();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingSshRuntime(false);
    }
  };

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
        void refreshLightningStudios();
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

  const handleCompleteLightningOAuth = async (e?: React.FormEvent) => {
    e?.preventDefault();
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
        void refreshLightningStudios();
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

  const handleLaunchLightningStudio = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanedName = lightningStudioName.trim();
    if (!cleanedName) return;
    setLaunchingLightning(true);
    setLightningLaunchError(null);
    setError(null);
    try {
      const cleanedTeamspace = lightningTeamspace.trim();
      const created = await reishiApi.startLightningStudio({
        studio_name: cleanedName,
        machine: lightningMachine,
        teamspace: cleanedTeamspace || null,
        interruptible: lightningInterruptible,
        configure_ssh: lightningConfigureSsh,
        bootstrap_export_cell: true,
        create_notebook: true,
      });
      setShowLaunchLightning(false);
      const targetNotebookId = created.notebook_id ?? undefined;
      await fetchListAndGateway(targetNotebookId, undefined, undefined, created);
      if (targetNotebookId) {
        if (targetNotebookId === selectedId) {
          await fetchDetail(targetNotebookId);
        } else {
          setSelectedId(targetNotebookId);
        }
        setLiveFollow(true);
      }
    } catch (err) {
      setLightningLaunchError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingLightning(false);
    }
  };

  const handleSwitchLightningMachine = async (studioName: string) => {
    if (!switchMachineTarget) return;
    setSwitchingLightningMachine(true);
    setLightningActionNotice(null);
    setError(null);
    try {
      const updated = await reishiApi.switchLightningMachine(studioName, {
        machine: switchMachineTarget,
      });
      setLightningStudios((prev) => mergeLightningStudio(prev, updated));
      setLightningActionNotice(
        `Switched ${studioName} to ${updated.machine}${updated.interruptible ? ' (Spot)' : ''}.`,
      );
      await refreshLightningStudios(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSwitchingLightningMachine(false);
    }
  };

  const handleRestartLightningKernel = async (studioName: string) => {
    setRestartingLightningKernel(true);
    setLightningActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopLightningStudio(studioName, {
        restart_only: true,
        remove_ssh_config: false,
      });
      setLightningActionNotice(res.detail || `Kernel restarted for ${studioName}.`);
      await refreshLightningStudios();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRestartingLightningKernel(false);
    }
  };

  const handleStopLightningStudio = async (studioName: string) => {
    setStoppingLightningStudio(true);
    setLightningActionNotice(null);
    setError(null);
    try {
      const res = await reishiApi.stopLightningStudio(studioName, {
        restart_only: false,
        remove_ssh_config: true,
      });
      setLiveFollow(false);
      setLightningActionNotice(res.detail || `Studio ${studioName} stopped.`);
      setLightningStudios((prev) => prev.filter((s) => s.studio_name !== studioName));
      await refreshLightningStudios();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingLightningStudio(false);
    }
  };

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
      await fetchListAndGateway(created.notebook_id);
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
    const newIndex = detail.cells.length;
    dirtyCellsRef.current.add(newIndex);
    setDetail({ ...detail, cells: [...detail.cells, newCell] });
    setCellSources((prev) => [...prev, '']);
  };

  const handleRunCell = async (cellIndex: number) => {
    if (!detail) return;
    setRunningCell(cellIndex);
    setError(null);
    const source = cellSources[cellIndex] ?? '';
    try {
      const res = await reishiApi.executeNotebookCell(detail.notebook_id, {
        cell_index: cellIndex,
        source,
      });
      dirtyCellsRef.current.delete(cellIndex);
      setCellResults((prev) => ({ ...prev, [cellIndex]: res }));
      setDetail((prevDetail) => {
        if (!prevDetail || prevDetail.notebook_id !== detail.notebook_id) return prevDetail;
        const nextCells = prevDetail.cells.map((c, idx) =>
          idx === cellIndex
            ? {
                ...c,
                source,
                outputs: res.outputs.length > 0 ? res.outputs : c.outputs,
              }
            : c,
        );
        return { ...prevDetail, cells: nextCells };
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningCell(null);
    }
  };

  const activeColabSessionName = detail?.kernel_target?.startsWith('colab:')
    ? detail.kernel_target.slice('colab:'.length).trim()
    : null;
  const activeColabSession = activeColabSessionName
    ? colabSessions.find(
        (s) =>
          s.session_name === activeColabSessionName ||
          (detail?.notebook_id && s.notebook_id === detail.notebook_id),
      ) ?? null
    : null;
  const activeSshCommand = activeColabSessionName
    ? activeColabSession?.ssh_command || `ssh reishi-colab-${activeColabSessionName}`
    : null;

  const activeSshTarget = parseSshKernelTarget(detail?.kernel_target);
  const activeRemoteSession = activeSshTarget
    ? remoteSessions.find(
        (s) =>
          (s.host_id === activeSshTarget.hostId &&
            s.session_name === activeSshTarget.sessionName) ||
          (detail?.notebook_id && s.notebook_id === detail.notebook_id),
      ) ?? null
    : null;
  const activeRemoteHostConfig = activeSshTarget
    ? remoteHosts.find((h) => h.host_id === activeSshTarget.hostId) ?? null
    : null;
  const activeRemoteHardware =
    activeRemoteSession?.hardware_sku || activeRemoteHostConfig?.hardware_sku || null;
  const activeRemoteRuntimeMode =
    activeRemoteSession?.runtime_mode || activeRemoteHostConfig?.default_runtime_mode || 'host';
  const activeRemoteDockerImage =
    activeRemoteSession?.docker_image ?? activeRemoteHostConfig?.docker_image ?? null;
  const activeRemoteSshCommand = activeSshTarget
    ? activeRemoteSession?.ssh_command ||
      (activeRemoteHostConfig?.ssh_target
        ? activeRemoteHostConfig.port && activeRemoteHostConfig.port !== 22
          ? `ssh -p ${activeRemoteHostConfig.port} ${activeRemoteHostConfig.ssh_target}`
          : `ssh ${activeRemoteHostConfig.ssh_target}`
        : `ssh ${activeSshTarget.hostId}`)
    : null;
  const selectedSshHostConfig =
    remoteHosts.find((h) => h.host_id === sshHostId) ?? remoteHosts[0] ?? null;

  const effectiveOAuthUrl = colabOAuthUrl ?? colabAuth?.oauth_auth_url ?? null;
  const colabUsageSummary = colabAuth?.usage_summary ?? colabSessionsUsage ?? null;

  const activeLightningStudioName = parseLightningKernelTarget(detail?.kernel_target);
  const activeLightningStudio = activeLightningStudioName
    ? lightningStudios.find(
        (s) =>
          s.studio_name === activeLightningStudioName ||
          (detail?.notebook_id && s.notebook_id === detail.notebook_id),
      ) ?? null
    : null;
  const activeLightningSshCommand = activeLightningStudioName
    ? activeLightningStudio?.ssh_command ||
      `ssh ${activeLightningStudio?.ssh_host_alias || `reishi-lightning-${activeLightningStudioName}`}`
    : null;
  const effectiveLightningOAuthUrl =
    lightningOAuthUrl ?? lightningAuth?.oauth_auth_url ?? null;
  const switchMachineOptions: readonly string[] =
    activeLightningStudio?.machine &&
    !(LIGHTNING_MACHINES as readonly string[]).includes(activeLightningStudio.machine)
      ? [activeLightningStudio.machine, ...LIGHTNING_MACHINES]
      : LIGHTNING_MACHINES;

  useEffect(() => {
    if (activeLightningStudio?.machine) {
      setSwitchMachineTarget(activeLightningStudio.machine);
    } else if (activeLightningStudioName) {
      setSwitchMachineTarget('L4');
    }
  }, [activeLightningStudioName, activeLightningStudio?.machine]);

  return (
    <div className="space-y-5">
      {/* Top Gateway & Google Colab Runtime / OAuth Bar */}
      <div className="telemetry-panel p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-[#93b4ff]" />
              <h2 className="text-sm font-medium tracking-tight text-white">Notebook Workbench</h2>
            </div>
            {gateway ? (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <Badge
                  tone={
                    gateway.enabled && gateway.reachable
                      ? 'emerald'
                      : gateway.enabled
                        ? 'amber'
                        : 'slate'
                  }
                >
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

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setShowLaunchLightning((v) => !v);
                setShowLaunchColab(false);
                setShowLaunchSsh(false);
                setShowCreate(false);
              }}
              className="telemetry-btn-subtle"
            >
              <Zap className="h-3.5 w-3.5 text-amber-400" />
              Launch Lightning Studio
            </button>
            <button
              type="button"
              onClick={() => {
                setShowLaunchSsh((v) => !v);
                setShowLaunchColab(false);
                setShowLaunchLightning(false);
                setShowCreate(false);
              }}
              className="telemetry-btn-subtle"
            >
              <Server className="h-3.5 w-3.5" />
              Launch Tailscale SSH
            </button>
            <button
              type="button"
              onClick={() => {
                setShowLaunchColab((v) => !v);
                setShowLaunchSsh(false);
                setShowLaunchLightning(false);
                setShowCreate(false);
              }}
              className="telemetry-btn-subtle"
            >
              <Cpu className="h-3.5 w-3.5" />
              Launch Colab Runtime
            </button>
            <button
              type="button"
              onClick={() => {
                setShowCreate((v) => !v);
                setShowLaunchColab(false);
                setShowLaunchSsh(false);
                setShowLaunchLightning(false);
              }}
              className="telemetry-btn-primary"
            >
              <Plus className="h-3.5 w-3.5" />
              New Notebook
            </button>
          </div>
        </div>

        {/* Google Colab OAuth Status & One-Click Connect Row */}
        <div
          data-testid="colab-oauth-bar"
          className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.08] pt-3"
        >
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <Cloud className="h-3.5 w-3.5 text-[#93b4ff]" />
            <span className="font-mono text-[11px] font-medium text-slate-300">Google Colab</span>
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
            {colabUsageSummary && (
              <span
                title={colabUsageSummary}
                className="inline-flex max-w-full items-center truncate rounded-md border border-blue-500/30 bg-blue-500/10 px-2 py-0.5 font-mono text-[10.5px] font-medium text-blue-300 sm:max-w-[460px]"
              >
                <span className="truncate">{colabUsageSummary}</span>
              </span>
            )}
            {colabSessions.length > 0 && (
              <Badge tone="emerald">
                {colabSessions.length} active runtime{colabSessions.length === 1 ? '' : 's'}
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleStartColabOAuth()}
              disabled={colabOAuthStarting || (colabAuth !== null && !colabAuth.cli_installed)}
              className="telemetry-btn-secondary"
            >
              <KeyRound className="h-3.5 w-3.5 text-[#93b4ff]" />
              {colabOAuthStarting
                ? 'Starting OAuth…'
                : colabOAuthPolling
                  ? 'Waiting for OAuth…'
                  : colabAuth?.authenticated
                    ? 'Reconnect Colab (OAuth)'
                    : 'Connect Colab (OAuth)'}
            </button>
          </div>
        </div>

        {effectiveOAuthUrl && !colabAuth?.authenticated && (
          <div
            data-testid="colab-oauth-consent-banner"
            className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#93b4ff]/30 bg-[#93b4ff]/[0.07] px-3 py-2 text-xs"
          >
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-medium text-[#b4ccff]">
                Complete Google OAuth consent in your browser (credentials save directly to OS keychain):
              </div>
              <a
                href={effectiveOAuthUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-0.5 inline-flex items-center gap-1 break-all font-mono text-[11px] text-[#93b4ff] underline decoration-[#93b4ff]/40 hover:text-white"
              >
                {effectiveOAuthUrl}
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

      {/* Inline Launch Lightning.ai Studio Panel */}
      {showLaunchLightning && (
        <form
          onSubmit={handleLaunchLightningStudio}
          data-testid="launch-lightning-panel"
          className="telemetry-panel space-y-3 border-amber-400/25 p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                <Zap className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                <h3 className="truncate text-xs font-semibold text-white">
                  Launch Lightning.ai Studio
                </h3>
              </div>
              <p className="text-[11px] text-slate-400">
                Provisions a Lightning Studio CPU/GPU machine, configures OpenSSH access, bootstraps the ReiShI telemetry export cell, and opens a Live Follow notebook.
              </p>
            </div>
            {lightningAuth?.authenticated ? (
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <Badge tone="emerald" className="max-w-full overflow-hidden">
                  <span className="truncate">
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
                {lightningStudios.length > 0 && (
                  <Badge tone="amber">
                    {lightningStudios.length} active studio
                    {lightningStudios.length === 1 ? '' : 's'}
                  </Badge>
                )}
              </div>
            ) : lightningAuth && !lightningAuth.cli_installed ? (
              <Badge tone="amber">CLI missing</Badge>
            ) : (
              <Badge tone="amber">OAuth recommended before launch</Badge>
            )}
          </div>

          {!lightningAuth?.authenticated && (
            <div
              data-testid="launch-lightning-auth-banner"
              className="space-y-2 rounded-lg border border-white/[0.08] bg-[#040507] p-3 text-xs"
            >
              {lightningAuth && !lightningAuth.cli_installed ? (
                <div className="space-y-1.5">
                  <div className="font-medium text-amber-200">
                    Lightning.ai CLI is not installed on this host
                  </div>
                  <div className="flex min-w-0 flex-wrap items-center gap-2 text-[11px] text-slate-300">
                    <span>Install with:</span>
                    <code className="min-w-0 truncate rounded bg-white/[0.06] px-2 py-0.5 font-mono text-[10.5px] text-amber-200">
                      curl -LsSf https://lightning.ai/cli/install.sh | sh
                    </code>
                  </div>
                </div>
              ) : (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="min-w-0 flex-1">
                    <div className="text-[11px] font-medium text-slate-200">
                      Connect your Lightning.ai account via one-click browser OAuth (saved to OS keychain):
                    </div>
                    {lightningAuth?.detail && (
                      <div
                        className="mt-0.5 truncate font-mono text-[10.5px] text-slate-400"
                        title={lightningAuth.detail}
                      >
                        {lightningAuth.detail}
                      </div>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleStartLightningOAuth()}
                    disabled={lightningOAuthStarting}
                    className="telemetry-btn-secondary shrink-0"
                  >
                    <KeyRound className="h-3.5 w-3.5 text-amber-400" />
                    {lightningOAuthStarting
                      ? 'Starting OAuth…'
                      : lightningOAuthPolling
                        ? 'Waiting for OAuth…'
                        : 'Connect Lightning.ai (OAuth)'}
                  </button>
                </div>
              )}

              {(lightningOAuthPolling ||
                lightningAuth?.oauth_flow_state === 'pending_consent' ||
                Boolean(effectiveLightningOAuthUrl)) &&
                !lightningAuth?.authenticated && (
                <div
                  data-testid="lightning-oauth-consent-banner"
                  className="space-y-2 rounded-lg border border-amber-400/30 bg-amber-500/[0.07] px-3 py-2.5 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0 flex-1">
                      <div className="text-[11px] font-medium text-amber-200">
                        1. Approve Lightning.ai sign-in in your browser, then paste the return code below:
                      </div>
                      {effectiveLightningOAuthUrl && (
                        <a
                          href={effectiveLightningOAuthUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="mt-0.5 inline-flex max-w-full items-center gap-1 break-all font-mono text-[11px] text-amber-300 underline decoration-amber-400/40 hover:text-white"
                        >
                          {effectiveLightningOAuthUrl}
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
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      type="text"
                      value={lightningOAuthCode}
                      onChange={(e) => setLightningOAuthCode(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') {
                          e.preventDefault();
                          void handleCompleteLightningOAuth();
                        }
                      }}
                      placeholder="Paste return code from Lightning.ai…"
                      aria-label="Lightning.ai OAuth return code"
                      data-testid="lightning-oauth-code-input"
                      autoComplete="off"
                      spellCheck={false}
                      className="telemetry-input min-w-[220px] flex-1 font-mono text-xs"
                    />
                    <button
                      type="button"
                      onClick={() => void handleCompleteLightningOAuth()}
                      disabled={lightningOAuthSubmitting || !lightningOAuthCode.trim()}
                      data-testid="lightning-oauth-code-submit"
                      className="telemetry-btn-primary shrink-0"
                    >
                      {lightningOAuthSubmitting ? 'Verifying…' : 'Submit Return Code'}
                    </button>
                  </div>
                </div>
              )}

              {lightningOAuthError && (
                <div className="font-mono text-[11px] text-rose-300">{lightningOAuthError}</div>
              )}
            </div>
          )}

          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[190px] flex-1">
              <label
                htmlFor="lightning-studio-name"
                className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
              >
                Studio Name
              </label>
              <input
                id="lightning-studio-name"
                type="text"
                required
                value={lightningStudioName}
                onChange={(e) => setLightningStudioName(e.target.value)}
                placeholder="reishi-lightning-1"
                className="telemetry-input w-full font-mono text-xs"
              />
            </div>

            <div className="min-w-[150px]">
              <label
                htmlFor="lightning-machine"
                className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
              >
                Machine
              </label>
              <select
                id="lightning-machine"
                value={lightningMachine}
                onChange={(e) => setLightningMachine(e.target.value)}
                className="telemetry-input w-full font-mono text-xs"
              >
                {LIGHTNING_MACHINES.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <div className="min-w-[200px] flex-1">
              <label
                htmlFor="lightning-teamspace"
                className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
              >
                Teamspace (optional)
              </label>
              <input
                id="lightning-teamspace"
                type="text"
                value={lightningTeamspace}
                onChange={(e) => setLightningTeamspace(e.target.value)}
                placeholder="default teamspace or owner/name"
                className="telemetry-input w-full font-mono text-xs"
              />
            </div>

            <label
              htmlFor="lightning-interruptible"
              className="flex cursor-pointer items-center gap-2 rounded-lg border border-white/[0.08] bg-[#040507] px-3 py-2 text-xs text-slate-200"
            >
              <input
                id="lightning-interruptible"
                type="checkbox"
                checked={lightningInterruptible}
                onChange={(e) => setLightningInterruptible(e.target.checked)}
                className="h-3.5 w-3.5 accent-amber-400"
              />
              <span>Interruptible (Spot)</span>
            </label>

            <label
              htmlFor="lightning-auto-ssh"
              className="flex cursor-pointer items-center gap-2 rounded-lg border border-white/[0.08] bg-[#040507] px-3 py-2 text-xs text-slate-200"
            >
              <input
                id="lightning-auto-ssh"
                type="checkbox"
                checked={lightningConfigureSsh}
                onChange={(e) => setLightningConfigureSsh(e.target.checked)}
                className="h-3.5 w-3.5 accent-amber-400"
              />
              <span className="font-mono text-[11px]">Auto-configure SSH</span>
            </label>
          </div>

          {lightningLaunchError && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 font-mono text-[11px] text-rose-200">
              {lightningLaunchError}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button type="submit" disabled={launchingLightning} className="telemetry-btn-primary">
              <Zap className="h-3.5 w-3.5" />
              {launchingLightning
                ? 'Starting Studio…'
                : 'Start Studio & Auto-Attach Notebook'}
            </button>
            <button
              type="button"
              onClick={() => {
                setShowLaunchLightning(false);
                setLightningLaunchError(null);
              }}
              className="telemetry-btn-secondary"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {/* Inline Launch Tailscale SSH Runtime Panel */}
      {showLaunchSsh && (
        <form
          onSubmit={handleLaunchSshRuntime}
          data-testid="launch-ssh-panel"
          className="telemetry-panel space-y-3 border-emerald-400/25 p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0">
              <h3 className="text-xs font-semibold text-white">
                Launch Tailscale SSH Accelerator Runtime
              </h3>
              <p className="text-[11px] text-slate-400">
                Starts a persistent Python kernel over Tailscale SSH (Docker accelerator container or host Python), bootstraps the ReiShI telemetry export bridge, and opens a Live Follow notebook.
              </p>
            </div>
            {selectedSshHostConfig && (
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <Badge tone="emerald" className="max-w-full overflow-hidden">
                  <Cpu className="h-3 w-3 shrink-0" />
                  <span className="truncate">{selectedSshHostConfig.hardware_sku}</span>
                </Badge>
                <Badge tone="violet">
                  default: {selectedSshHostConfig.default_runtime_mode}
                </Badge>
              </div>
            )}
          </div>

          {remoteHosts.length === 0 ? (
            <div
              data-testid="launch-ssh-empty-hint"
              className="space-y-2.5 rounded-lg border border-white/[0.08] bg-[#040507] p-3 text-xs text-slate-300"
            >
              <div className="font-medium text-slate-100">
                No Tailscale SSH hosts configured yet
              </div>
              <p className="text-[11px] text-slate-400">
                Define one or more remote hosts under{' '}
                <code className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10.5px] text-[#b4ccff]">
                  [connectors.ssh_hosts.&lt;id&gt;]
                </code>{' '}
                in{' '}
                <code className="rounded bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10.5px] text-[#b4ccff]">
                  config/reishi.toml
                </code>{' '}
                (e.g. a Tenstorrent Blackhole devbox or bare-metal GPU host), then refresh.
              </p>
              <div>
                <button
                  type="button"
                  onClick={() => {
                    setShowLaunchSsh(false);
                    setSshLaunchError(null);
                  }}
                  className="telemetry-btn-secondary"
                >
                  Close
                </button>
              </div>
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-end gap-3">
                <div className="min-w-[240px] flex-1">
                  <label
                    htmlFor="ssh-host-select"
                    className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                  >
                    Remote Host
                  </label>
                  <select
                    id="ssh-host-select"
                    value={sshHostId || remoteHosts[0]?.host_id || ''}
                    onChange={(e) => setSshHostId(e.target.value)}
                    className="telemetry-input w-full font-mono text-xs"
                  >
                    {remoteHosts.map((host) => (
                      <option key={host.host_id} value={host.host_id}>
                        {`${host.host_id} — ${host.hardware_sku} (${host.ssh_target})`}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="min-w-[180px] flex-1">
                  <label
                    htmlFor="ssh-session-name"
                    className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                  >
                    Session Name
                  </label>
                  <input
                    id="ssh-session-name"
                    type="text"
                    required
                    value={sshSessionName}
                    onChange={(e) => setSshSessionName(e.target.value)}
                    placeholder="tt-research-1"
                    className="telemetry-input w-full font-mono text-xs"
                  />
                </div>

                <div className="min-w-[220px]">
                  <label
                    htmlFor="ssh-runtime-mode"
                    className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
                  >
                    Runtime Mode
                  </label>
                  <select
                    id="ssh-runtime-mode"
                    value={sshRuntimeMode}
                    onChange={(e) =>
                      setSshRuntimeMode(e.target.value as RemoteRuntimeModeOption)
                    }
                    className="telemetry-input w-full font-mono text-xs"
                  >
                    <option value="auto">Auto (Host Default)</option>
                    <option value="docker">Docker (tt-metalium / Accelerator)</option>
                    <option value="host">Host Python</option>
                  </select>
                </div>
              </div>

              {selectedSshHostConfig && (
                <div className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[10.5px] text-slate-400">
                  <span className="truncate" title={selectedSshHostConfig.work_dir}>
                    work_dir: {selectedSshHostConfig.work_dir}
                  </span>
                  {selectedSshHostConfig.docker_image && (
                    <span
                      className="min-w-0 max-w-full truncate text-slate-500"
                      title={selectedSshHostConfig.docker_image}
                    >
                      image: {selectedSshHostConfig.docker_image}
                    </span>
                  )}
                </div>
              )}

              {sshLaunchError && (
                <div className="rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 font-mono text-[11px] text-rose-200">
                  {sshLaunchError}
                </div>
              )}

              <div className="flex flex-wrap items-center gap-2">
                <button type="submit" disabled={launchingSsh} className="telemetry-btn-primary">
                  <Server className="h-3.5 w-3.5" />
                  {launchingSsh
                    ? 'Starting SSH Runtime…'
                    : 'Start SSH Runtime & Auto-Attach Notebook'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setShowLaunchSsh(false);
                    setSshLaunchError(null);
                  }}
                  className="telemetry-btn-secondary"
                >
                  Cancel
                </button>
              </div>
            </>
          )}
        </form>
      )}

      {/* Inline Launch Colab Runtime Panel */}
      {showLaunchColab && (
        <form
          onSubmit={handleLaunchColabRuntime}
          data-testid="launch-colab-panel"
          className="telemetry-panel space-y-3 border-[#93b4ff]/25 p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold text-white">Launch Google Colab Runtime</h3>
              <p className="text-[11px] text-slate-400">
                Provisions a GPU/TPU runtime, writes an OpenSSH ProxyCommand alias, bootstraps the ReiShI telemetry export cell, and opens a Live Follow notebook.
              </p>
            </div>
            {colabAuth && !colabAuth.authenticated && (
              <Badge tone="amber">OAuth recommended before launch</Badge>
            )}
          </div>

          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[200px] flex-1">
              <label
                htmlFor="colab-session-name"
                className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
              >
                Session Name
              </label>
              <input
                id="colab-session-name"
                type="text"
                required
                value={colabSessionName}
                onChange={(e) => setColabSessionName(e.target.value)}
                placeholder="reishi-colab-1"
                className="telemetry-input w-full font-mono text-xs"
              />
            </div>

            <div className="min-w-[160px]">
              <label
                htmlFor="colab-accelerator"
                className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
              >
                Accelerator
              </label>
              <select
                id="colab-accelerator"
                value={colabAccelerator}
                onChange={(e) => setColabAccelerator(e.target.value as ColabAcceleratorOption)}
                className="telemetry-input w-full font-mono text-xs"
              >
                {COLAB_ACCELERATORS.map((acc) => (
                  <option key={acc} value={acc}>
                    {acc}
                  </option>
                ))}
              </select>
            </div>

            <label
              htmlFor="colab-high-mem"
              className="flex cursor-pointer items-center gap-2 rounded-lg border border-white/[0.08] bg-[#040507] px-3 py-2 text-xs text-slate-200"
            >
              <input
                id="colab-high-mem"
                type="checkbox"
                checked={colabHighMem}
                onChange={(e) => setColabHighMem(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#93b4ff]"
              />
              <span>High-RAM</span>
            </label>

            <label
              htmlFor="colab-auto-ssh"
              className="flex cursor-pointer items-center gap-2 rounded-lg border border-white/[0.08] bg-[#040507] px-3 py-2 text-xs text-slate-200"
            >
              <input
                id="colab-auto-ssh"
                type="checkbox"
                checked={colabConfigureSsh}
                onChange={(e) => setColabConfigureSsh(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#93b4ff]"
              />
              <span className="font-mono text-[11px]">Auto-SSH (~/.ssh/config)</span>
            </label>
          </div>

          {colabLaunchError && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-950/30 px-3 py-2 font-mono text-[11px] text-rose-200">
              {colabLaunchError}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button type="submit" disabled={launchingColab} className="telemetry-btn-primary">
              <Cpu className="h-3.5 w-3.5" />
              {launchingColab
                ? 'Starting Runtime…'
                : 'Start Runtime & Auto-Attach Notebook'}
            </button>
            <button
              type="button"
              onClick={() => {
                setShowLaunchColab(false);
                setColabLaunchError(null);
              }}
              className="telemetry-btn-secondary"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {showCreate && (
        <form
          onSubmit={handleCreateNotebook}
          className="telemetry-panel flex flex-wrap items-end gap-3 p-4"
        >
          <div className="min-w-[220px] flex-1">
            <label
              htmlFor="nb-title"
              className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
            >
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
            <label
              htmlFor="nb-kernel"
              className="mb-1 block font-mono text-[10px] uppercase text-slate-400"
            >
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

      {error && <ErrorBanner message={error} onRetry={() => void fetchListAndGateway()} />}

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
                const isColab = Boolean(nb.kernel_target?.startsWith('colab:'));
                const lightningStudioForNb = parseLightningKernelTarget(nb.kernel_target);
                const isLightning = Boolean(lightningStudioForNb);
                const matchedLightningStudio = lightningStudioForNb
                  ? lightningStudios.find(
                      (s) =>
                        s.studio_name === lightningStudioForNb ||
                        s.notebook_id === nb.notebook_id,
                    )
                  : null;
                const sshTarget = parseSshKernelTarget(nb.kernel_target);
                const isSsh = Boolean(sshTarget);
                const matchedSshSession = sshTarget
                  ? remoteSessions.find(
                      (s) =>
                        s.host_id === sshTarget.hostId &&
                        s.session_name === sshTarget.sessionName,
                    )
                  : null;
                const matchedSshHost = sshTarget
                  ? remoteHosts.find((h) => h.host_id === sshTarget.hostId)
                  : null;
                const sshHardware =
                  matchedSshSession?.hardware_sku ?? matchedSshHost?.hardware_sku ?? null;
                return (
                  <button
                    key={nb.notebook_id}
                    type="button"
                    onClick={() => setSelectedId(nb.notebook_id)}
                    className={`w-full min-w-0 px-3.5 py-3 text-left transition ${
                      active
                        ? 'border-l-2 border-[#93b4ff] bg-[#93b4ff]/[0.08]'
                        : 'hover:bg-white/[0.025]'
                    }`}
                  >
                    <div className="truncate text-xs font-semibold text-slate-100">{nb.title}</div>
                    <div className="mt-1 flex min-w-0 flex-wrap items-center gap-1.5">
                      {isColab && <Badge tone="blue">Colab</Badge>}
                      {isLightning && (
                        <Badge tone="amber">
                          <Zap className="h-3 w-3 shrink-0" />
                          Lightning
                        </Badge>
                      )}
                      {isLightning && matchedLightningStudio?.machine && (
                        <Badge tone="violet" className="max-w-full overflow-hidden">
                          <span className="truncate" title={matchedLightningStudio.machine}>
                            {matchedLightningStudio.machine}
                          </span>
                        </Badge>
                      )}
                      {isSsh && <Badge tone="violet">SSH</Badge>}
                      {isSsh && sshHardware && (
                        <Badge tone="emerald" className="max-w-full overflow-hidden">
                          <span className="truncate" title={sshHardware}>
                            {sshHardware}
                          </span>
                        </Badge>
                      )}
                      {nb.kernel_target && (
                        <Badge
                          tone={
                            isColab
                              ? 'emerald'
                              : isLightning
                                ? 'amber'
                                : isSsh
                                  ? 'cyan'
                                  : 'blue'
                          }
                          className="max-w-full overflow-hidden"
                        >
                          <span className="truncate" title={nb.kernel_target}>
                            {nb.kernel_target}
                          </span>
                        </Badge>
                      )}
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
          <div className="min-w-0 space-y-4 xl:col-span-9">
            {detailLoading && !detail ? (
              <div className="telemetry-panel flex h-48 items-center justify-center font-mono text-xs text-slate-400">
                Loading notebook cells…
              </div>
            ) : detail ? (
              <>
                <div className="telemetry-panel flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                  <div className="min-w-0 flex-1">
                    <h3 className="truncate text-sm font-semibold text-slate-100">
                      {detail.title}
                    </h3>
                    <div className="mt-0.5 flex min-w-0 flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400">
                      <span className="truncate">{detail.notebook_id}</span>
                      {detail.kernel_target && (
                        <Badge tone="cyan" className="max-w-full overflow-hidden">
                          <span className="truncate">{detail.kernel_target}</span>
                        </Badge>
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

                {/* Active Colab Session Strip */}
                {activeColabSessionName && (
                  <div
                    data-testid="active-colab-strip"
                    className="telemetry-panel space-y-2.5 border-[#93b4ff]/25 bg-[#070a10] px-4 py-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-2">
                        <Badge tone="cyan">colab:{activeColabSessionName}</Badge>
                        {activeColabSession?.hardware && (
                          <Badge tone="emerald">
                            <Cpu className="h-3 w-3" />
                            {activeColabSession.hardware}
                            {activeColabSession.high_mem ? ' · High-RAM' : ''}
                          </Badge>
                        )}
                        {activeColabSession?.status && (
                          <Badge
                            tone={activeColabSession.status === 'running' ? 'emerald' : 'amber'}
                          >
                            {activeColabSession.status}
                          </Badge>
                        )}
                        {activeSshCommand && (
                          <div className="inline-flex items-center gap-1.5 rounded-md border border-white/[0.08] bg-[#040507] px-2.5 py-1 font-mono text-[11px] text-slate-200">
                            <Terminal className="h-3 w-3 text-[#93b4ff]" />
                            <code data-testid="colab-ssh-command">{activeSshCommand}</code>
                            <button
                              type="button"
                              onClick={() => void handleCopySshCommand(activeSshCommand)}
                              aria-label="Copy SSH command"
                              className="ml-1 inline-flex items-center gap-1 text-[10px] text-slate-400 transition hover:text-white"
                            >
                              {copiedSsh ? (
                                <>
                                  <Check className="h-3 w-3 text-[#34d399]" />
                                  <span className="text-[#34d399]">Copied</span>
                                </>
                              ) : (
                                <Copy className="h-3 w-3" />
                              )}
                            </button>
                          </div>
                        )}
                        {activeColabSession?.colab_url && (
                          <a
                            href={activeColabSession.colab_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="telemetry-btn-subtle py-1 text-[11px]"
                          >
                            <ExternalLink className="h-3 w-3" />
                            Open in Colab
                          </a>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          aria-pressed={liveFollow}
                          onClick={() => setLiveFollow((v) => !v)}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                            liveFollow
                              ? 'border-[#34d399]/40 bg-[#34d399]/10 text-[#34d399] hover:bg-[#34d399]/15'
                              : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:text-white'
                          }`}
                        >
                          <span
                            className={`h-2 w-2 rounded-full ${
                              liveFollow ? 'animate-pulse bg-[#34d399]' : 'bg-slate-500'
                            }`}
                          />
                          Live Follow
                        </button>
                        <button
                          type="button"
                          disabled={restartingKernel || stoppingRuntime}
                          onClick={() => void handleRestartColabKernel(activeColabSessionName)}
                          className="telemetry-btn-secondary"
                        >
                          <RotateCw
                            className={`h-3.5 w-3.5 ${restartingKernel ? 'animate-spin' : ''}`}
                          />
                          {restartingKernel ? 'Restarting…' : 'Restart Kernel'}
                        </button>
                        <button
                          type="button"
                          disabled={stoppingRuntime || restartingKernel}
                          onClick={() => void handleStopColabRuntime(activeColabSessionName)}
                          className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:border-rose-400/50 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Square className="h-3 w-3" />
                          {stoppingRuntime ? 'Stopping…' : 'Stop Runtime'}
                        </button>
                      </div>
                    </div>

                    {colabActionNotice && (
                      <div
                        data-testid="colab-action-notice"
                        className="rounded-md border border-[#34d399]/25 bg-[#34d399]/[0.07] px-3 py-1.5 font-mono text-[11px] text-[#34d399]"
                      >
                        {colabActionNotice}
                      </div>
                    )}
                  </div>
                )}

                {/* Active Lightning.ai Studio Session Strip */}
                {activeLightningStudioName && (
                  <div
                    data-testid="active-lightning-strip"
                    className="telemetry-panel space-y-2.5 border-amber-400/25 bg-[#070a10] px-4 py-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        <Badge tone="amber" className="max-w-full overflow-hidden">
                          <Zap className="h-3 w-3 shrink-0" />
                          <span className="truncate">lightning:{activeLightningStudioName}</span>
                        </Badge>
                        {activeLightningStudio?.machine && (
                          <Badge tone="violet" className="max-w-full overflow-hidden">
                            <Cpu className="h-3 w-3 shrink-0" />
                            <span
                              data-testid="lightning-machine-badge"
                              className="truncate"
                              title={activeLightningStudio.machine}
                            >
                              {activeLightningStudio.machine}
                            </span>
                          </Badge>
                        )}
                        {activeLightningStudio?.interruptible && <Badge tone="amber">Spot</Badge>}
                        {activeLightningStudio?.status ? (
                          <Badge
                            tone={
                              activeLightningStudio.status === 'running' ||
                              activeLightningStudio.status === 'ready'
                                ? 'emerald'
                                : 'amber'
                            }
                          >
                            {activeLightningStudio.status}
                          </Badge>
                        ) : (
                          <Badge tone="slate">detached</Badge>
                        )}
                        {activeLightningStudio?.teamspace && (
                          <Badge tone="slate" className="max-w-full overflow-hidden">
                            <span className="truncate" title={activeLightningStudio.teamspace}>
                              {activeLightningStudio.teamspace}
                            </span>
                          </Badge>
                        )}
                        {activeLightningSshCommand && (
                          <div className="inline-flex min-w-0 max-w-full items-center gap-1.5 rounded-md border border-white/[0.08] bg-[#040507] px-2.5 py-1 font-mono text-[11px] text-slate-200">
                            <Terminal className="h-3 w-3 shrink-0 text-amber-400" />
                            <code
                              data-testid="lightning-ssh-command"
                              className="truncate"
                              title={activeLightningSshCommand}
                            >
                              {activeLightningSshCommand}
                            </code>
                            <button
                              type="button"
                              onClick={() => void handleCopySshCommand(activeLightningSshCommand)}
                              aria-label="Copy SSH command"
                              className="ml-1 inline-flex shrink-0 items-center gap-1 text-[10px] text-slate-400 transition hover:text-white"
                            >
                              {copiedSsh ? (
                                <>
                                  <Check className="h-3 w-3 text-[#34d399]" />
                                  <span className="text-[#34d399]">Copied</span>
                                </>
                              ) : (
                                <Copy className="h-3 w-3" />
                              )}
                            </button>
                          </div>
                        )}
                        {activeLightningStudio?.studio_url && (
                          <a
                            href={activeLightningStudio.studio_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="telemetry-btn-subtle py-1 text-[11px]"
                          >
                            <ExternalLink className="h-3 w-3" />
                            Open Studio
                          </a>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <div className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-[#040507] px-2 py-1">
                          <label
                            htmlFor="lightning-switch-machine"
                            className="font-mono text-[10px] uppercase text-slate-400"
                          >
                            Switch Machine
                          </label>
                          <select
                            id="lightning-switch-machine"
                            aria-label="Switch Machine"
                            value={switchMachineTarget}
                            onChange={(e) => setSwitchMachineTarget(e.target.value)}
                            disabled={
                              switchingLightningMachine ||
                              stoppingLightningStudio ||
                              restartingLightningKernel
                            }
                            className="rounded border border-white/10 bg-[#090b0f] px-2 py-0.5 font-mono text-[11px] text-slate-100 focus:border-amber-400/60 focus:outline-none"
                          >
                            {switchMachineOptions.map((m) => (
                              <option key={m} value={m}>
                                {m}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            disabled={
                              switchingLightningMachine ||
                              stoppingLightningStudio ||
                              restartingLightningKernel ||
                              !switchMachineTarget
                            }
                            onClick={() =>
                              void handleSwitchLightningMachine(activeLightningStudioName)
                            }
                            className="inline-flex items-center gap-1 rounded-md border border-amber-400/35 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] font-medium text-amber-200 transition hover:border-amber-400/55 hover:bg-amber-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                          >
                            <Zap className="h-3 w-3" />
                            {switchingLightningMachine ? 'Switching…' : 'Switch'}
                          </button>
                        </div>

                        <button
                          type="button"
                          aria-pressed={liveFollow}
                          onClick={() => setLiveFollow((v) => !v)}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                            liveFollow
                              ? 'border-[#34d399]/40 bg-[#34d399]/10 text-[#34d399] hover:bg-[#34d399]/15'
                              : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:text-white'
                          }`}
                        >
                          <span
                            className={`h-2 w-2 rounded-full ${
                              liveFollow ? 'animate-pulse bg-[#34d399]' : 'bg-slate-500'
                            }`}
                          />
                          Live Follow
                        </button>
                        <button
                          type="button"
                          disabled={
                            restartingLightningKernel ||
                            stoppingLightningStudio ||
                            switchingLightningMachine
                          }
                          onClick={() =>
                            void handleRestartLightningKernel(activeLightningStudioName)
                          }
                          className="telemetry-btn-secondary"
                        >
                          <RotateCw
                            className={`h-3.5 w-3.5 ${restartingLightningKernel ? 'animate-spin' : ''}`}
                          />
                          {restartingLightningKernel ? 'Restarting…' : 'Restart Kernel'}
                        </button>
                        <button
                          type="button"
                          disabled={
                            stoppingLightningStudio ||
                            restartingLightningKernel ||
                            switchingLightningMachine
                          }
                          onClick={() =>
                            void handleStopLightningStudio(activeLightningStudioName)
                          }
                          className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:border-rose-400/50 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Square className="h-3 w-3" />
                          {stoppingLightningStudio ? 'Stopping…' : 'Stop Studio'}
                        </button>
                      </div>
                    </div>

                    {lightningActionNotice && (
                      <div
                        data-testid="lightning-action-notice"
                        className="rounded-md border border-[#34d399]/25 bg-[#34d399]/[0.07] px-3 py-1.5 font-mono text-[11px] text-[#34d399]"
                      >
                        {lightningActionNotice}
                      </div>
                    )}
                  </div>
                )}

                {/* Active Tailscale SSH / Tenstorrent Session Strip */}
                {activeSshTarget && (
                  <div
                    data-testid="active-ssh-strip"
                    className="telemetry-panel space-y-2.5 border-emerald-400/25 bg-[#070a10] px-4 py-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex min-w-0 flex-wrap items-center gap-2">
                        <Badge tone="violet" className="max-w-full overflow-hidden">
                          <Server className="h-3 w-3 shrink-0" />
                          <span className="truncate">
                            {activeSshTarget.hostId} : {activeSshTarget.sessionName}
                          </span>
                        </Badge>
                        {activeRemoteHardware && (
                          <Badge tone="emerald" className="max-w-full overflow-hidden">
                            <Cpu className="h-3 w-3 shrink-0" />
                            <span className="truncate" title={activeRemoteHardware}>
                              {activeRemoteHardware}
                            </span>
                          </Badge>
                        )}
                        <Badge
                          tone={activeRemoteRuntimeMode === 'docker' ? 'cyan' : 'slate'}
                          className="max-w-full overflow-hidden"
                        >
                          <span
                            className="truncate"
                            title={activeRemoteDockerImage ?? activeRemoteRuntimeMode}
                          >
                            {formatRemoteRuntimePill(
                              activeRemoteRuntimeMode,
                              activeRemoteDockerImage,
                            )}
                          </span>
                        </Badge>
                        {activeRemoteSession?.status ? (
                          <Badge
                            tone={
                              activeRemoteSession.status === 'running' ||
                              activeRemoteSession.status === 'ready'
                                ? 'emerald'
                                : 'amber'
                            }
                          >
                            {activeRemoteSession.status}
                          </Badge>
                        ) : (
                          <Badge tone="slate">detached</Badge>
                        )}
                        {activeRemoteSshCommand && (
                          <div className="inline-flex min-w-0 max-w-full items-center gap-1.5 rounded-md border border-white/[0.08] bg-[#040507] px-2.5 py-1 font-mono text-[11px] text-slate-200">
                            <Terminal className="h-3 w-3 shrink-0 text-[#93b4ff]" />
                            <code
                              data-testid="ssh-host-command"
                              className="truncate"
                              title={activeRemoteSshCommand}
                            >
                              {activeRemoteSshCommand}
                            </code>
                            <button
                              type="button"
                              onClick={() => void handleCopySshCommand(activeRemoteSshCommand)}
                              aria-label="Copy SSH command"
                              className="ml-1 inline-flex shrink-0 items-center gap-1 text-[10px] text-slate-400 transition hover:text-white"
                            >
                              {copiedSsh ? (
                                <>
                                  <Check className="h-3 w-3 text-[#34d399]" />
                                  <span className="text-[#34d399]">Copied</span>
                                </>
                              ) : (
                                <Copy className="h-3 w-3" />
                              )}
                            </button>
                          </div>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          aria-pressed={liveFollow}
                          onClick={() => setLiveFollow((v) => !v)}
                          className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                            liveFollow
                              ? 'border-[#34d399]/40 bg-[#34d399]/10 text-[#34d399] hover:bg-[#34d399]/15'
                              : 'border-white/10 bg-white/[0.03] text-slate-300 hover:border-white/20 hover:text-white'
                          }`}
                        >
                          <span
                            className={`h-2 w-2 rounded-full ${
                              liveFollow ? 'animate-pulse bg-[#34d399]' : 'bg-slate-500'
                            }`}
                          />
                          Live Follow
                        </button>
                        <button
                          type="button"
                          disabled={restartingSshKernel || stoppingSshRuntime}
                          onClick={() =>
                            void handleRestartSshKernel(
                              activeSshTarget.hostId,
                              activeSshTarget.sessionName,
                            )
                          }
                          className="telemetry-btn-secondary"
                        >
                          <RotateCw
                            className={`h-3.5 w-3.5 ${restartingSshKernel ? 'animate-spin' : ''}`}
                          />
                          {restartingSshKernel ? 'Restarting…' : 'Restart Kernel'}
                        </button>
                        <button
                          type="button"
                          disabled={stoppingSshRuntime || restartingSshKernel}
                          onClick={() =>
                            void handleStopSshRuntime(
                              activeSshTarget.hostId,
                              activeSshTarget.sessionName,
                            )
                          }
                          className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:border-rose-400/50 hover:bg-rose-500/20 disabled:cursor-not-allowed disabled:opacity-45"
                        >
                          <Square className="h-3 w-3" />
                          {stoppingSshRuntime ? 'Stopping…' : 'Stop Runtime'}
                        </button>
                      </div>
                    </div>

                    {sshActionNotice && (
                      <div
                        data-testid="ssh-action-notice"
                        className="rounded-md border border-[#34d399]/25 bg-[#34d399]/[0.07] px-3 py-1.5 font-mono text-[11px] text-[#34d399]"
                      >
                        {sshActionNotice}
                      </div>
                    )}
                  </div>
                )}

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
                    const persistedOutputs = isCode ? parseCellOutputs(cell.outputs) : [];
                    const resultExtraOutputs = result
                      ? parseCellOutputs(result.outputs).filter(
                          (item) =>
                            item.kind === 'image_png' ||
                            item.kind === 'text_plain' ||
                            item.kind === 'error',
                        )
                      : [];
                    return (
                      <div key={idx} className="telemetry-panel overflow-hidden">
                        <div className="flex items-center justify-between border-b border-white/[0.08] bg-[#040507]/80 px-3.5 py-2">
                          <div className="flex items-center gap-2 font-mono text-[11px]">
                            <span className="text-slate-500">[{idx}]</span>
                            <Badge tone={isCode ? 'cyan' : 'slate'}>{cell.cell_type}</Badge>
                            {isCode && cell.execution_count != null && (
                              <span className="text-[10px] text-slate-500">
                                In [{cell.execution_count}]
                              </span>
                            )}
                          </div>
                          {isCode && (
                            <button
                              type="button"
                              onClick={() => void handleRunCell(idx)}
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
                            onFocus={() => {
                              focusedCellRef.current = idx;
                            }}
                            onBlur={() => {
                              if (focusedCellRef.current === idx) {
                                focusedCellRef.current = null;
                              }
                            }}
                            onChange={(e) => {
                              dirtyCellsRef.current.add(idx);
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

                        {result ? (
                          <div
                            data-testid={`cell-output-${idx}`}
                            className="border-t border-white/[0.08] bg-[#040507] p-3 font-mono text-[11px]"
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
                              <pre className="overflow-x-auto whitespace-pre-wrap rounded border border-white/[0.08] bg-[#090b0f] p-2.5 text-slate-200">
                                {result.stdout}
                              </pre>
                            )}
                            {result.stderr && (
                              <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded border border-rose-500/30 bg-rose-950/30 p-2.5 text-rose-200">
                                {result.stderr}
                              </pre>
                            )}
                            {resultExtraOutputs.map((out, outIdx) =>
                              out.kind === 'image_png' ? (
                                <div
                                  key={outIdx}
                                  className="mt-2 overflow-hidden rounded-lg border border-white/[0.08] bg-black p-2"
                                >
                                  <img
                                    src={`data:image/png;base64,${out.content}`}
                                    alt={`Cell ${idx} output ${outIdx + 1}`}
                                    className="max-h-[480px] max-w-full rounded object-contain"
                                  />
                                </div>
                              ) : out.kind === 'error' ? (
                                <pre
                                  key={outIdx}
                                  className="mt-2 overflow-x-auto whitespace-pre-wrap rounded border border-rose-500/30 bg-rose-950/30 p-2.5 text-rose-200"
                                >
                                  {out.content}
                                </pre>
                              ) : (
                                <pre
                                  key={outIdx}
                                  className="mt-2 overflow-x-auto whitespace-pre-wrap rounded border border-white/[0.08] bg-[#090b0f] p-2.5 text-slate-300"
                                >
                                  {out.content}
                                </pre>
                              ),
                            )}
                            {!result.stdout &&
                              !result.stderr &&
                              resultExtraOutputs.length === 0 &&
                              result.outputs.length === 0 && (
                                <div className="text-slate-500">(No output emitted)</div>
                              )}
                          </div>
                        ) : (
                          persistedOutputs.length > 0 && (
                            <div
                              data-testid={`cell-output-${idx}`}
                              className="border-t border-white/[0.08] bg-[#040507] p-3 font-mono text-[11px]"
                            >
                              <div className="mb-2 flex items-center justify-between text-[10px]">
                                <span className="uppercase tracking-wider text-slate-500">
                                  {cell.execution_count != null
                                    ? `Out [${cell.execution_count}]`
                                    : 'Cell Output'}
                                </span>
                                {liveFollow &&
                                  (activeColabSessionName ||
                                    activeSshTarget ||
                                    activeLightningStudioName) && (
                                    <span className="text-[#34d399]">live synced</span>
                                  )}
                              </div>
                              <div className="space-y-2">
                                {persistedOutputs.map((out, outIdx) =>
                                  out.kind === 'stdout' ? (
                                    <pre
                                      key={outIdx}
                                      className="overflow-x-auto whitespace-pre-wrap rounded border border-white/[0.08] bg-[#090b0f] p-2.5 text-slate-200"
                                    >
                                      {out.content}
                                    </pre>
                                  ) : out.kind === 'stderr' || out.kind === 'error' ? (
                                    <pre
                                      key={outIdx}
                                      className="overflow-x-auto whitespace-pre-wrap rounded border border-rose-500/30 bg-rose-950/30 p-2.5 text-rose-200"
                                    >
                                      {out.content}
                                    </pre>
                                  ) : out.kind === 'image_png' ? (
                                    <div
                                      key={outIdx}
                                      className="overflow-hidden rounded-lg border border-white/[0.08] bg-black p-2"
                                    >
                                      <img
                                        src={`data:image/png;base64,${out.content}`}
                                        alt={`Cell ${idx} output ${outIdx + 1}`}
                                        className="max-h-[480px] max-w-full rounded object-contain"
                                      />
                                    </div>
                                  ) : (
                                    <pre
                                      key={outIdx}
                                      className="overflow-x-auto whitespace-pre-wrap rounded border border-white/[0.08] bg-[#090b0f] p-2.5 text-slate-300"
                                    >
                                      {out.content}
                                    </pre>
                                  ),
                                )}
                              </div>
                            </div>
                          )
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
