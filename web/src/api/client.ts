import {
  armBackendBypass,
  clearApiCache,
  clearInFlight,
  consumeForceNetwork,
  getCachedEntry,
  getInFlight,
  isCacheablePath,
  isCacheablePayload,
  peekCachedJson,
  setCachedJson,
  setInFlight,
  shouldAttachNoCacheHeader,
} from './cache';
import type {
  AcademicPaperRecord,
  AnomalyForensicsResponse,
  ApprovalDecisionRequest,
  ApprovalDecisionResponse,
  ApprovalListResponse,
  ArxivSearchRequest,
  ArxivSearchResponse,
  AuthStatusResponse,
  AutoIngestResponse,
  AutoIngestScanPathRequest,
  AutoIngestScanS3Request,
  AutoIngestStatusResponse,
  AutoIngestUploadRequest,
  ColabAuthStatus,
  ColabExecResponse,
  ColabOAuthStartResult,
  ColabSessionItem,
  ColabSessionListResponse,
  ColabStopSessionResponse,
  CompareRunsResponse,
  CompareXAxis,
  ConnectorsResponse,
  CptFrontierPolicy,
  CreateIdeaPayload,
  CreateIncidentPayload,
  CreateNotebookPayload,
  DatasetDownloadResult,
  DatasetExportFormat,
  DatasetExportSummaryResponse,
  DeleteIntegrityRuleResponse,
  EntityIntegritySummary,
  ExecColabSessionRequest,
  ExecLightningStudioRequest,
  ExecRemoteSessionRequest,
  ExperimentItem,
  ExperimentsResponse,
  FrontierViewResponse,
  FrontierXAxis,
  GraduationPrRequest,
  GraduationPrResponse,
  HarnessGateObservationRequest,
  HarnessGraftResponse,
  HarnessProposeRequest,
  HarnessProposeResponse,
  HarnessReplayResponse,
  HarnessStateResponse,
  HeadroomOverviewResponse,
  HealthResponse,
  IdeaInboxResponse,
  IdeaItem,
  IncidentItem,
  IncidentsResponse,
  IntegrityFeedbackRequest,
  IntegrityFeedbackResponse,
  IntegrityReportQueryParams,
  IntegrityReportResponse,
  IntegrityScanRequest,
  LightningAuthStatus,
  LightningExecResponse,
  LightningOAuthStartResult,
  LightningStopStudioResponse,
  LightningStudioItem,
  LightningStudioListResponse,
  LiteraturePresetsResponse,
  LookaheadBudgetResponse,
  MonorepoViewResponse,
  NotebookDetail,
  NotebookExecuteResult,
  NotebookGatewayStatus,
  NotebookItem,
  NotebooksResponse,
  NotificationStatusResponse,
  PaperListResponse,
  PaperRecommendationBatchResponse,
  PaperRecommendationListResponse,
  RecursionCycleItem,
  RecursionCycleRequest,
  DeterminismAuditReportItem,
  RecursionSchedulerConfigureRequest,
  RecursionSchedulerStatusItem,
  RecursionStatusResponse,
  PaperRecommendationRecord,
  PaperRecommendRequest,
  PaperSynthesizeRequest,
  PriorArtCheckRequest,
  PriorArtCheckResponse,
  ProtocolFreezeItem,
  ProtocolVerificationResponse,
  ProvidersResponse,
  RelayBootstrapRequest,
  RelayBootstrapResponse,
  RemoteExecResponse,
  RemoteHostListResponse,
  RemoteHostProbeResponse,
  RemoteSessionItem,
  RemoteStopSessionResponse,
  ResolveIncidentPayload,
  RunsResponse,
  RunTelemetryResponse,
  SealedAuditAlertsResponse,
  SealedAuditResultsResponse,
  StartColabSessionRequest,
  StartLightningStudioRequest,
  StartRemoteSessionRequest,
  StopColabSessionRequest,
  StopLightningStudioRequest,
  StopRemoteSessionRequest,
  SwitchLightningMachineRequest,
  TeachIntegrityRuleRequest,
  TeachIntegrityRuleResponse,
  WebhookDeliveryResponse,
  WebhookTestRequest,
} from './types';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail || `HTTP ${status}`);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail || `HTTP ${status}`;
  }
}

function buildQuery(params: Record<string, string | number | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && String(value).trim() !== '') {
      sp.set(key, String(value));
    }
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : '';
}

export interface RequestCacheOptions {
  bypassCache?: boolean;
  ttlMs?: number;
}

const READ_ONLY_POST_PATHS = new Set<string>([
  '/api/experiments/prior-art',
  '/api/incidents/match-symptoms',
  '/api/telemetry/refresh',
]);

async function executeJsonFetch<T>(
  path: string,
  options: RequestInit,
  adminToken: string | undefined,
  attachNoCache: boolean,
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (adminToken && adminToken.trim() !== '') {
    headers.set('X-Reishi-Admin-Token', adminToken.trim());
  }
  if (attachNoCache) {
    headers.set('X-Reishi-No-Cache', '1');
  }

  const res = await fetch(path, { ...options, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status} ${res.statusText}`.trim();
    try {
      const payload = (await res.json()) as { detail?: unknown; error?: unknown; message?: unknown };
      if (typeof payload.detail === 'string') {
        detail = payload.detail;
      } else if (typeof payload.error === 'string') {
        detail = payload.error;
      } else if (typeof payload.message === 'string') {
        detail = payload.message;
      }
    } catch {
      const text = await res.text().catch(() => '');
      if (text.trim()) {
        detail = text.trim();
      }
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  adminToken?: string,
  cacheOpts?: RequestCacheOptions,
): Promise<T> {
  const method = (options.method ?? 'GET').toUpperCase();

  if (method !== 'GET') {
    const result = await executeJsonFetch<T>(
      path,
      options,
      adminToken,
      Boolean(cacheOpts?.bypassCache),
    );
    const basePath = path.split('?')[0];
    if (!READ_ONLY_POST_PATHS.has(basePath)) {
      clearApiCache();
    }
    return result;
  }

  const hasAdminToken = Boolean(adminToken && adminToken.trim() !== '');
  const forceOnce = consumeForceNetwork();
  const bypassCache = Boolean(cacheOpts?.bypassCache) || forceOnce;
  const cacheable = !hasAdminToken && isCacheablePath(path);

  if (!bypassCache && cacheable) {
    const cached = getCachedEntry<T>(path, cacheOpts?.ttlMs);
    if (cached) {
      if (cached.isFresh) {
        return cached.data;
      }
      // Stale-While-Revalidate: return cached payload immediately and refresh silently in background.
      if (!getInFlight<T>(path)) {
        const bgPromise = (async (): Promise<T> => {
          try {
            const freshData = await executeJsonFetch<T>(path, options, adminToken, false);
            if (isCacheablePayload(freshData)) {
              setCachedJson(path, freshData, cacheOpts?.ttlMs);
            }
            return freshData;
          } catch {
            return cached.data;
          } finally {
            clearInFlight(path);
          }
        })();
        setInFlight(path, bgPromise);
      }
      return cached.data;
    }

    const existing = getInFlight<T>(path);
    if (existing) {
      return existing;
    }
  }

  const attachNoCache = bypassCache || shouldAttachNoCacheHeader();

  if (!cacheable || bypassCache) {
    const json = await executeJsonFetch<T>(path, options, adminToken, attachNoCache);
    if (cacheable && isCacheablePayload(json)) {
      setCachedJson(path, json, cacheOpts?.ttlMs);
    }
    return json;
  }

  const networkPromise = (async (): Promise<T> => {
    try {
      const json = await executeJsonFetch<T>(path, options, adminToken, attachNoCache);
      if (isCacheablePayload(json)) {
        setCachedJson(path, json, cacheOpts?.ttlMs);
      }
      return json;
    } finally {
      clearInFlight(path);
    }
  })();
  setInFlight(path, networkPromise);
  return networkPromise;
}

export const reishiApi = {
  clearCache: () => clearApiCache(),

  peekCache: peekCachedJson,

  forceRefreshTelemetry: () => {
    clearApiCache();
    armBackendBypass();
    return requestJson<Record<string, unknown>>('/api/telemetry/refresh', {
      method: 'POST',
    });
  },

  getHealth: (opts?: { fresh?: boolean }) =>
    requestJson<HealthResponse>('/api/health', {}, undefined, {
      bypassCache: opts?.fresh,
    }),

  getFrontierView: (
    params: {
      evalSuiteId?: string;
      domain?: string;
      xAxis?: FrontierXAxis;
      cptPolicy?: CptFrontierPolicy;
      baseCheckpoint?: string;
    } = {},
  ) =>
    requestJson<FrontierViewResponse>(
      `/api/views/frontier${buildQuery({
        eval_suite_id: params.evalSuiteId,
        domain: params.domain,
        x_axis: params.xAxis ?? 'direct_flops',
        cpt_policy:
          params.cptPolicy && params.cptPolicy !== 'accounted_only'
            ? params.cptPolicy
            : undefined,
        base_checkpoint: params.baseCheckpoint || undefined,
      })}`,
    ),

  getMonorepoView: () => requestJson<MonorepoViewResponse>('/api/views/monorepo'),

  getExperiments: (params: { axis?: string; verdict?: string; q?: string; limit?: number } = {}) =>
    requestJson<ExperimentsResponse>(
      `/api/experiments${buildQuery({
        axis: params.axis,
        verdict: params.verdict,
        q: params.q,
        limit: params.limit ?? 50,
      })}`,
    ),

  getExperiment: (idOrCode: string) =>
    requestJson<ExperimentItem>(`/api/experiments/${encodeURIComponent(idOrCode)}`),

  checkPriorArt: (body: PriorArtCheckRequest) =>
    requestJson<PriorArtCheckResponse>('/api/experiments/prior-art', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getRuns: (params: { status?: string; limit?: number } = {}) =>
    requestJson<RunsResponse>(
      `/api/runs${buildQuery({
        status: params.status,
        limit: params.limit ?? 50,
      })}`,
    ),

  getRunTelemetry: (runId: string, limit = 500) =>
    requestJson<RunTelemetryResponse>(
      `/api/runs/${encodeURIComponent(runId)}/telemetry${buildQuery({ limit })}`,
    ),

  getAnomalyForensics: (runId: string, step: number) =>
    requestJson<AnomalyForensicsResponse>(
      `/api/runs/${encodeURIComponent(runId)}/anomalies/${encodeURIComponent(String(step))}`,
    ),

  compareRuns: (runIds: string[], xAxis: CompareXAxis = 'step') =>
    requestJson<CompareRunsResponse>(
      `/api/views/compare${buildQuery({
        run_ids: runIds.join(','),
        x_axis: xAxis,
      })}`,
    ),

  getHeadroomOverview: () =>
    requestJson<HeadroomOverviewResponse>('/api/views/headroom'),

  getIdeaInbox: (status?: string) =>
    requestJson<IdeaInboxResponse>(`/api/idea-inbox${buildQuery({ status })}`),

  createIdea: (body: CreateIdeaPayload) =>
    requestJson<IdeaItem>('/api/idea-inbox', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  updateIdeaStatus: (ideaId: string, status: string) =>
    requestJson<IdeaItem>(`/api/idea-inbox/${encodeURIComponent(ideaId)}`, {
      method: 'PATCH',
      body: JSON.stringify({ status }),
    }),

  getIncidents: (params: { status?: string; category?: string; q?: string } = {}) =>
    requestJson<IncidentsResponse>(
      `/api/incidents${buildQuery({
        status: params.status,
        category: params.category,
        q: params.q,
      })}`,
    ),

  createIncident: (body: CreateIncidentPayload) =>
    requestJson<IncidentItem>('/api/incidents', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  resolveIncident: (idOrCode: string, body: ResolveIncidentPayload) =>
    requestJson<IncidentItem>(`/api/incidents/${encodeURIComponent(idOrCode)}/resolve`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getConnectors: () => requestJson<ConnectorsResponse>('/api/connectors'),

  getProviders: () => requestJson<ProvidersResponse>('/api/providers'),

  getNotebooks: () => requestJson<NotebooksResponse>('/api/notebooks'),

  createNotebook: (body: CreateNotebookPayload) =>
    requestJson<NotebookItem>('/api/notebooks', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getNotebook: (notebookId: string, opts?: { fresh?: boolean }) =>
    requestJson<NotebookDetail>(
      `/api/notebooks/${encodeURIComponent(notebookId)}`,
      {},
      undefined,
      { bypassCache: opts?.fresh },
    ),

  executeNotebookCell: (
    notebookId: string,
    body: { cell_index: number; source: string; timeout_sec?: number },
  ) =>
    requestJson<NotebookExecuteResult>(
      `/api/notebooks/${encodeURIComponent(notebookId)}/execute`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  getNotebookGatewayStatus: () =>
    requestJson<NotebookGatewayStatus>('/api/notebooks/gateway-status'),

  getColabAuthStatus: (opts?: { fresh?: boolean }) =>
    requestJson<ColabAuthStatus>('/api/colab/auth/status', {}, undefined, {
      bypassCache: opts?.fresh,
    }),

  startColabOAuth: () =>
    requestJson<ColabOAuthStartResult>('/api/colab/auth/oauth/start', {
      method: 'POST',
    }),

  getColabSessions: (opts?: { fresh?: boolean }) =>
    requestJson<ColabSessionListResponse>('/api/colab/sessions', {}, undefined, {
      bypassCache: opts?.fresh,
    }),

  startColabSession: (body: StartColabSessionRequest) =>
    requestJson<ColabSessionItem>('/api/colab/sessions', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  execColabSession: (sessionName: string, body: ExecColabSessionRequest) =>
    requestJson<ColabExecResponse>(
      `/api/colab/sessions/${encodeURIComponent(sessionName)}/exec`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  stopColabSession: (sessionName: string, body: StopColabSessionRequest = {}) =>
    requestJson<ColabStopSessionResponse>(
      `/api/colab/sessions/${encodeURIComponent(sessionName)}/stop`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  getLightningAuthStatus: (opts?: { fresh?: boolean }) =>
    requestJson<LightningAuthStatus>('/api/lightning/auth/status', {}, undefined, {
      bypassCache: opts?.fresh,
    }),

  startLightningOAuth: (opts?: { forceRestart?: boolean }) =>
    requestJson<LightningOAuthStartResult>(
      `/api/lightning/auth/oauth/start${buildQuery({
        force_restart: opts?.forceRestart ? 'true' : undefined,
      })}`,
      {
        method: 'POST',
      },
    ),

  completeLightningOAuth: (code: string) =>
    requestJson<LightningAuthStatus>('/api/lightning/auth/oauth/complete', {
      method: 'POST',
      body: JSON.stringify({ code }),
    }),

  getLightningStudios: (teamspace?: string, opts?: { fresh?: boolean }) =>
    requestJson<LightningStudioListResponse>(
      `/api/lightning/studios${buildQuery({ teamspace })}`,
      {},
      undefined,
      { bypassCache: opts?.fresh },
    ),

  startLightningStudio: (body: StartLightningStudioRequest) =>
    requestJson<LightningStudioItem>('/api/lightning/studios', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  switchLightningMachine: (studioName: string, body: SwitchLightningMachineRequest) =>
    requestJson<LightningStudioItem>(
      `/api/lightning/studios/${encodeURIComponent(studioName)}/switch-machine`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  execLightningStudio: (studioName: string, body: ExecLightningStudioRequest) =>
    requestJson<LightningExecResponse>(
      `/api/lightning/studios/${encodeURIComponent(studioName)}/exec`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  stopLightningStudio: (studioName: string, body: StopLightningStudioRequest = {}) =>
    requestJson<LightningStopStudioResponse>(
      `/api/lightning/studios/${encodeURIComponent(studioName)}/stop`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  getRemoteHosts: () => requestJson<RemoteHostListResponse>('/api/remote-hosts'),

  probeRemoteHost: (hostId: string) =>
    requestJson<RemoteHostProbeResponse>(
      `/api/remote-hosts/${encodeURIComponent(hostId)}/probe`,
      {
        method: 'POST',
      },
    ),

  getRemoteHostSessions: (hostId?: string) =>
    requestJson<RemoteHostListResponse>(
      `/api/remote-hosts/sessions${buildQuery({ host_id: hostId })}`,
    ),

  startRemoteHostSession: (body: StartRemoteSessionRequest) =>
    requestJson<RemoteSessionItem>('/api/remote-hosts/sessions', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  execRemoteHostSession: (
    hostId: string,
    sessionName: string,
    body: ExecRemoteSessionRequest,
  ) =>
    requestJson<RemoteExecResponse>(
      `/api/remote-hosts/${encodeURIComponent(hostId)}/sessions/${encodeURIComponent(sessionName)}/exec`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  stopRemoteHostSession: (
    hostId: string,
    sessionName: string,
    body: StopRemoteSessionRequest = {},
  ) =>
    requestJson<RemoteStopSessionResponse>(
      `/api/remote-hosts/${encodeURIComponent(hostId)}/sessions/${encodeURIComponent(sessionName)}/stop`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  getAuthStatus: () => requestJson<AuthStatusResponse>('/api/auth/status'),

  mintRelayBootstrapToken: (body: RelayBootstrapRequest, adminToken?: string) =>
    requestJson<RelayBootstrapResponse>(
      '/api/relay/bootstrap-token',
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
      adminToken,
    ),

  getSealedAuditResults: (adminToken?: string) =>
    requestJson<SealedAuditResultsResponse>('/api/sealed-audit/results', {}, adminToken),

  getSealedAuditAlerts: (adminToken?: string) =>
    requestJson<SealedAuditAlertsResponse>('/api/sealed-audit/alerts', {}, adminToken),

  getIngestStatus: () => requestJson<AutoIngestStatusResponse>('/api/ingest/status'),

  uploadIngestArtifacts: (body: AutoIngestUploadRequest) =>
    requestJson<AutoIngestResponse>('/api/ingest/upload', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  scanIngestPath: (body: AutoIngestScanPathRequest) =>
    requestJson<AutoIngestResponse>('/api/ingest/scan-path', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  scanIngestS3: (body: AutoIngestScanS3Request = {}) =>
    requestJson<AutoIngestResponse>('/api/ingest/scan-s3', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getExportSummary: (
    params: {
      includePositive?: boolean;
      includeNegative?: boolean;
      includeNeutral?: boolean;
      includeRaw?: boolean;
      axis?: string;
      maxRawRowsPerTable?: number;
    } = {},
  ) =>
    requestJson<DatasetExportSummaryResponse>(
      `/api/export/summary${buildQuery({
        include_positive:
          params.includePositive !== undefined ? String(params.includePositive) : undefined,
        include_negative:
          params.includeNegative !== undefined ? String(params.includeNegative) : undefined,
        include_neutral:
          params.includeNeutral !== undefined ? String(params.includeNeutral) : undefined,
        include_raw: params.includeRaw !== undefined ? String(params.includeRaw) : undefined,
        axis: params.axis,
        max_raw_rows_per_table: params.maxRawRowsPerTable,
      })}`,
    ),

  downloadDataset: async (params: {
    format: DatasetExportFormat;
    includePositive?: boolean;
    includeNegative?: boolean;
    includeNeutral?: boolean;
    includeRaw?: boolean;
    axis?: string;
    maxRawRowsPerTable?: number;
  }): Promise<DatasetDownloadResult> => {
    const qs = buildQuery({
      format: params.format,
      include_positive:
        params.includePositive !== undefined ? String(params.includePositive) : undefined,
      include_negative:
        params.includeNegative !== undefined ? String(params.includeNegative) : undefined,
      include_neutral:
        params.includeNeutral !== undefined ? String(params.includeNeutral) : undefined,
      include_raw: params.includeRaw !== undefined ? String(params.includeRaw) : undefined,
      axis: params.axis,
      max_raw_rows_per_table: params.maxRawRowsPerTable,
    });
    const res = await fetch(`/api/export/dataset${qs}`);
    if (!res.ok) {
      let detail = `HTTP ${res.status} ${res.statusText}`.trim();
      try {
        const payload = (await res.json()) as { detail?: string };
        if (payload.detail) detail = payload.detail;
      } catch {
        // fallback to status text
      }
      throw new ApiError(res.status, detail);
    }
    const blob = await res.blob();
    const disp = res.headers.get('Content-Disposition') ?? '';
    const match = /filename="([^"]+)"/i.exec(disp);
    const defaultExt = params.format === 'zip' ? 'zip' : 'jsonl';
    const filename = match?.[1] ?? `reishi_rsi_dataset.${defaultExt}`;
    const recordCount = Number(res.headers.get('X-Reishi-Export-Records') ?? '0') || 0;
    const pairCount = Number(res.headers.get('X-Reishi-Export-Pairs') ?? '0') || 0;
    const sha256 = res.headers.get('X-Reishi-Export-Sha256');
    return { blob, filename, recordCount, pairCount, sha256 };
  },

  getIntegrityReport: (
    params: IntegrityReportQueryParams = {},
    opts?: { fresh?: boolean },
  ) =>
    requestJson<IntegrityReportResponse>(
      `/api/integrity/report${buildQuery({
        include_info:
          params.include_info !== undefined ? String(params.include_info) : undefined,
        include_dismissed:
          params.include_dismissed !== undefined ? String(params.include_dismissed) : undefined,
        learn: params.learn !== undefined ? String(params.learn) : undefined,
        limit: params.limit,
      })}`,
      {},
      undefined,
      { bypassCache: opts?.fresh },
    ),

  scanIntegrity: (body: IntegrityScanRequest = {}) =>
    requestJson<IntegrityReportResponse>('/api/integrity/scan', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getRunIntegrity: (runId: string) =>
    requestJson<EntityIntegritySummary>(
      `/api/integrity/runs/${encodeURIComponent(runId)}`,
    ),

  getExperimentIntegrity: (expId: string) =>
    requestJson<EntityIntegritySummary>(
      `/api/integrity/experiments/${encodeURIComponent(expId)}`,
    ),

  recordIntegrityFeedback: (body: IntegrityFeedbackRequest) =>
    requestJson<IntegrityFeedbackResponse>('/api/integrity/feedback', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  teachIntegrityRule: (body: TeachIntegrityRuleRequest) =>
    requestJson<TeachIntegrityRuleResponse>('/api/integrity/rules', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  deleteIntegrityRule: (ruleId: string) =>
    requestJson<DeleteIntegrityRuleResponse>(
      `/api/integrity/rules/${encodeURIComponent(ruleId)}`,
      {
        method: 'DELETE',
      },
    ),

  getApprovals: (
    params: { status?: string; requestKind?: string; limit?: number; fresh?: boolean } = {},
  ) =>
    requestJson<ApprovalListResponse>(
      `/api/approvals${buildQuery({
        status: params.status,
        request_kind: params.requestKind,
        limit: params.limit,
      })}`,
      {},
      undefined,
      { bypassCache: params.fresh },
    ),

  decideApproval: (approvalId: string, body: ApprovalDecisionRequest) =>
    requestJson<ApprovalDecisionResponse>(
      `/api/approvals/${encodeURIComponent(approvalId)}/decide`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  getNotificationStatus: (opts?: { fresh?: boolean }) =>
    requestJson<NotificationStatusResponse>('/api/notifications/status', {}, undefined, {
      bypassCache: opts?.fresh,
    }),

  testNotificationWebhook: (body: WebhookTestRequest = {}) =>
    requestJson<WebhookDeliveryResponse>('/api/notifications/test', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  openGraduationPr: (body: GraduationPrRequest) =>
    requestJson<GraduationPrResponse>('/api/graduation-pr', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getLiteraturePresets: () =>
    requestJson<LiteraturePresetsResponse>('/api/literature/presets'),

  listLiteraturePapers: (
    params: {
      axis?: string;
      mechanism?: string;
      search?: string;
      minMultiplierScore?: number;
      limit?: number;
      fresh?: boolean;
    } = {},
  ) =>
    requestJson<PaperListResponse>(
      `/api/literature/papers${buildQuery({
        axis: params.axis,
        mechanism: params.mechanism,
        search: params.search,
        min_multiplier_score: params.minMultiplierScore,
        limit: params.limit,
      })}`,
      {},
      undefined,
      { bypassCache: params.fresh },
    ),

  searchLiteraturePapers: (body: ArxivSearchRequest) =>
    requestJson<ArxivSearchResponse>('/api/literature/search', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  fetchPaperSections: (paperId: string) =>
    requestJson<AcademicPaperRecord>(
      `/api/literature/papers/${encodeURIComponent(paperId)}/fetch-sections`,
      { method: 'POST' },
    ),

  listLiteratureRecommendations: (
    params: {
      kind?: string;
      axis?: string;
      status?: string;
      limit?: number;
      fresh?: boolean;
    } = {},
  ) =>
    requestJson<PaperRecommendationListResponse>(
      `/api/literature/recommendations${buildQuery({
        kind: params.kind,
        axis: params.axis,
        status: params.status,
        limit: params.limit,
      })}`,
      {},
      undefined,
      { bypassCache: params.fresh },
    ),

  recommendLiteraturePapers: (body: PaperRecommendRequest = {}) =>
    requestJson<PaperRecommendationBatchResponse>('/api/literature/recommend', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  synthesizeLiteratureCombo: (body: PaperSynthesizeRequest = {}) =>
    requestJson<PaperRecommendationBatchResponse>('/api/literature/synthesize', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  queueLiteratureRecommendation: (recommendationId: string, priorityOverride?: number) =>
    requestJson<PaperRecommendationRecord>(
      `/api/literature/recommendations/${encodeURIComponent(recommendationId)}/queue`,
      {
        method: 'POST',
        body: JSON.stringify(
          priorityOverride !== undefined ? { priority_override: priorityOverride } : {},
        ),
      },
    ),

  dismissLiteratureRecommendation: (recommendationId: string) =>
    requestJson<PaperRecommendationRecord>(
      `/api/literature/recommendations/${encodeURIComponent(recommendationId)}/dismiss`,
      { method: 'POST' },
    ),

  // Zone-B Self-Improving Harness, Guard, Replay & Protocols
  getHarnessState: (params: { branchLimit?: number; fresh?: boolean } = {}) =>
    requestJson<HarnessStateResponse>(
      `/api/harness/state${buildQuery({ branch_limit: params.branchLimit })}`,
      {},
      undefined,
      { bypassCache: params.fresh },
    ),

  proposeHarnessEdit: (body: HarnessProposeRequest) =>
    requestJson<HarnessProposeResponse>('/api/harness/propose', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  replayHarnessBranch: (
    branchId: string,
    body: {
      observations?: HarnessGateObservationRequest[];
      primary_gate?: string;
      min_se_multiple?: number;
    } = {},
  ) =>
    requestJson<HarnessReplayResponse>(
      `/api/harness/branches/${encodeURIComponent(branchId)}/replay`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      },
    ),

  promoteHarnessBranch: (branchId: string, actor = 'human', force = false) =>
    requestJson<{ version: Record<string, unknown>; branch: Record<string, unknown> }>(
      `/api/harness/branches/${encodeURIComponent(branchId)}/promote`,
      {
        method: 'POST',
        body: JSON.stringify({ actor, force }),
      },
    ),

  rollbackHarness: (targetVersionId: string, reason: string, actor = 'human') =>
    requestJson<{ version: Record<string, unknown>; branch: Record<string, unknown> }>(
      '/api/harness/rollback',
      {
        method: 'POST',
        body: JSON.stringify({ target_version_id: targetVersionId, reason, actor }),
      },
    ),

  graftHarnessBranches: (branchAId: string, branchBId: string, actor = 'composer') =>
    requestJson<HarnessGraftResponse>('/api/harness/graft', {
      method: 'POST',
      body: JSON.stringify({ branch_a_id: branchAId, branch_b_id: branchBId, actor }),
    }),

  freezeCampaignProtocol: (campaignId: string, notes = '', createdBy = 'human') =>
    requestJson<ProtocolFreezeItem>('/api/harness/protocols/freeze', {
      method: 'POST',
      body: JSON.stringify({ campaign_id: campaignId, notes, created_by: createdBy }),
    }),

  verifyCampaignProtocol: (campaignId: string, allowProtocolChange = false) =>
    requestJson<ProtocolVerificationResponse>('/api/harness/protocols/verify', {
      method: 'POST',
      body: JSON.stringify({
        campaign_id: campaignId,
        allow_protocol_change: allowProtocolChange,
      }),
    }),

  checkLookaheadBudget: (body: {
    candidate_gpu_hours: number;
    confirmation_runs?: number;
    eval_gpu_hours_per_run?: number;
    estimated_api_cost_usd?: number;
    daily_api_cost_used_usd?: number;
    requested_arms?: number;
  }) =>
    requestJson<LookaheadBudgetResponse>('/api/harness/budget/lookahead', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  // Closed-Loop Recursion & Feedback Engine
  getRecursionStatus: (params: { cycleLimit?: number; fresh?: boolean } = {}) =>
    requestJson<RecursionStatusResponse>(
      `/api/recursion/status${buildQuery({ cycle_limit: params.cycleLimit })}`,
      {},
      undefined,
      { bypassCache: params.fresh },
    ),

  runRecursionCycle: (body: RecursionCycleRequest = {}) =>
    requestJson<RecursionCycleItem>('/api/recursion/run-cycle', {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  verifyRecursionDeterminism: () =>
    requestJson<DeterminismAuditReportItem>('/api/recursion/verify', {
      method: 'POST',
      body: '{}',
    }),

  configureRecursionScheduler: (body: RecursionSchedulerConfigureRequest) =>
    requestJson<RecursionSchedulerStatusItem>('/api/recursion/scheduler', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
};
