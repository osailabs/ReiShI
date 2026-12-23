import type {
  AnomalyForensicsResponse,
  AuthStatusResponse,
  CompareRunsResponse,
  CompareXAxis,
  ConnectorsResponse,
  CreateIdeaPayload,
  CreateIncidentPayload,
  CreateNotebookPayload,
  ExperimentItem,
  ExperimentsResponse,
  FrontierViewResponse,
  FrontierXAxis,
  HeadroomOverviewResponse,
  HealthResponse,
  IdeaInboxResponse,
  IdeaItem,
  IncidentItem,
  IncidentsResponse,
  MonorepoViewResponse,
  NotebookDetail,
  NotebookExecuteResult,
  NotebookGatewayStatus,
  NotebookItem,
  NotebooksResponse,
  PriorArtCheckRequest,
  PriorArtCheckResponse,
  ProvidersResponse,
  RelayBootstrapRequest,
  RelayBootstrapResponse,
  ResolveIncidentPayload,
  RunsResponse,
  RunTelemetryResponse,
  SealedAuditAlertsResponse,
  SealedAuditResultsResponse,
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

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  adminToken?: string,
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (adminToken && adminToken.trim() !== '') {
    headers.set('X-Reishi-Admin-Token', adminToken.trim());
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

export const reishiApi = {
  getHealth: () => requestJson<HealthResponse>('/api/health'),

  getFrontierView: (params: { evalSuiteId?: string; xAxis?: FrontierXAxis } = {}) =>
    requestJson<FrontierViewResponse>(
      `/api/views/frontier${buildQuery({
        eval_suite_id: params.evalSuiteId,
        x_axis: params.xAxis ?? 'direct_flops',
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

  getNotebook: (notebookId: string) =>
    requestJson<NotebookDetail>(`/api/notebooks/${encodeURIComponent(notebookId)}`),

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
};
