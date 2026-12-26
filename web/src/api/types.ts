export type FrontierXAxis = 'direct_flops' | 'all_in_flops' | 'wallclock';
export type CptFrontierPolicy = 'accounted_only' | 'from_scratch_only' | 'cpt_only' | 'all';
export type CompareXAxis = 'step' | 'tokens' | 'direct_flops' | 'all_in_flops' | 'wallclock';

export interface HealthResponse {
  status: string;
  storage_mode: 'local' | 'remote';
  lab_name: string;
  autonomous_mode: boolean;
  human_admin_enabled: boolean;
  table_row_counts: Record<string, number>;
  experiment_count: number;
  run_count: number;
  incident_count: number;
  notebook_count: number;
  pending_approvals_count?: number;
  as_of: string;
}

export interface FrontierAnchor {
  anchor_id: string;
  version_tag: string;
  promoted_from_run_id: string | null;
  curve_fit_params: Record<string, number>;
  created_at: string;
}

export interface FrontierPoint {
  step: number;
  x: number;
  bpb: number;
  direct_flops: number;
  all_in_flops: number;
  wallclock_gpu_hours: number;
  tokens_seen: number;
  ts: string;
  domain?: string;
}

export interface FrontierInternalSeries {
  run_id: string;
  eval_suite_id?: string | null;
  domain?: string | null;
  experiment_short_code: string | null;
  experiment_title: string | null;
  axis: string | null;
  tier: string;
  status: string;
  schedule_phase: string;
  hardware_sku: string;
  is_pareto_frontier: boolean;
  training_origin?: 'from_scratch' | 'continued_pretrain_accounted' | 'continued_pretrain_unaccounted' | string;
  is_continued_pretrain?: boolean;
  upstream_flops_accounted?: boolean;
  parent_checkpoint_run_id?: string | null;
  base_checkpoint_id?: string | null;
  baseline_step0_bpb?: number | null;
  m_flop: number | null;
  m_wallclock: number | null;
  points: FrontierPoint[];
}

export interface BaseCheckpointItem {
  checkpoint_id: string;
  raw_ref?: string | null;
  run_count: number;
  active_or_queued_count: number;
  eval_suites: string[];
  best_bpb?: number | null;
}

export interface ExternalModelPoint {
  model_id: string;
  model_name: string;
  organization: string;
  flops_source_type: string;
  pretrain_flops: number;
  bpb: number | null;
  log_ppl: number | null;
  relative_flops: number | null;
}

export interface WaterfallItem {
  generation_seq: number;
  label: string;
  axis: string;
  promoted_run_id: string;
  incremental_m_flop: number;
  incremental_m_wallclock: number;
  cumulative_m_flop: number;
  cumulative_m_wallclock: number;
  created_at: string;
}

export interface FrontierViewResponse {
  eval_suite_id: string;
  available_eval_suites?: string[];
  domain?: string;
  available_domains?: string[];
  x_axis: FrontierXAxis;
  cpt_policy?: CptFrontierPolicy | string;
  base_checkpoint?: string | null;
  available_base_checkpoints?: BaseCheckpointItem[];
  cpt_run_count?: number;
  from_scratch_run_count?: number;
  excluded_unaccounted_cpt_runs?: string[];
  bootstrap_mode: boolean;
  active_anchor: FrontierAnchor | null;
  internal_series: FrontierInternalSeries[];
  external_models: ExternalModelPoint[];
  waterfall: WaterfallItem[];
}

export interface MonorepoPoint {
  run_id: string;
  experiment_short_code: string | null;
  ts: string;
  status?: string;
  is_pareto_frontier: boolean;
  pretrain_log_ppl: number | null;
  eval_log_ppl: number | null;
  eval_bpb: number | null;
  generalization_gap_log_ppl: number | null;
}

export interface CapabilityThreshold {
  threshold_id: string;
  label: string;
  metric_name: string;
  target_value: number;
  suite_id: string | null;
}

export interface MonorepoViewResponse {
  points: MonorepoPoint[];
  capability_thresholds: CapabilityThreshold[];
}

export interface ExperimentItem {
  experiment_id: string;
  short_code: string;
  title: string;
  axis: string;
  hypothesis: string;
  verdict: string;
  novelty_status: string;
  best_m_flop: number | null;
  best_m_wallclock: number | null;
  diagnosis: string | null;
  created_at: string;
}

export interface ExperimentsResponse {
  items: ExperimentItem[];
  total: number;
}

export interface PriorArtPrecedent {
  experiment_id?: string;
  short_code?: string;
  title?: string;
  axis?: string;
  verdict?: string;
  similarity?: number;
  score?: number;
  diagnosis?: string | null;
  [key: string]: unknown;
}

export interface PriorArtCheckRequest {
  title: string;
  hypothesis: string;
  axis?: string;
  diff_categories?: string[];
  config_diff?: Record<string, unknown>;
  top_k?: number;
}

export interface PriorArtCheckResponse {
  classification: string;
  recommended_novelty_status: string;
  suggested_action: string;
  exact_or_near_duplicate: PriorArtPrecedent | null;
  closest_precedents: PriorArtPrecedent[];
}

export interface RunItem {
  run_id: string;
  experiment_id?: string | null;
  experiment_short_code?: string | null;
  experiment_title?: string | null;
  axis?: string | null;
  status: string;
  tier: string;
  schedule_phase?: string | null;
  hardware_sku: string;
  is_pareto_frontier?: boolean;
  direct_flops?: number | null;
  all_in_flops?: number | null;
  wallclock_gpu_hours?: number | null;
  realized_tokens?: number | null;
  target_tokens?: number | null;
  final_uncheatable_bpb?: number | null;
  m_flop?: number | null;
  m_wallclock?: number | null;
  mean_mfu?: number | null;
  exit_classification?: string | null;
  created_at?: string | null;
  [key: string]: unknown;
}

export interface RunsResponse {
  items: RunItem[];
  total: number;
}

export interface RunTelemetryResponse {
  run_id: string;
  step_metrics: Record<string, unknown>[];
  resource_profiles: Record<string, unknown>[];
  optimizer_metrics: Record<string, unknown>[];
  weight_spectrum_metrics: Record<string, unknown>[];
  precision_metrics: Record<string, unknown>[];
  loss_anomalies: Record<string, unknown>[];
}

export interface SuspectDocument {
  doc_id: string;
  shard_uri: string;
  domain: string;
  byte_offset: number;
  byte_length: number;
  token_count: number;
  quality_score: number | null;
  mean_nll: number | null;
  has_nonfinite_nll: boolean;
}

export interface AnomalyForensicsResponse {
  run_id: string;
  step: number;
  anomalies: Record<string, unknown>[];
  step_window: Record<string, unknown>[];
  layer_metrics: Record<string, unknown>[];
  resource_profiles: Record<string, unknown>[];
  bad_batch_hash: string | null;
  suspect_documents: SuspectDocument[];
}

export interface ComparePointItem {
  step: number;
  x: number;
  train_loss: number | null;
  train_bpb: number | null;
  val_bpb_overall: number | null;
  lr: number | null;
}

export interface CompareSeriesItem {
  run_id: string;
  experiment_short_code: string | null;
  hardware_sku: string;
  schedule_phase: string;
  points: ComparePointItem[];
}

export interface CompareRunsResponse {
  x_axis: CompareXAxis;
  series: CompareSeriesItem[];
}

export interface MetaEfficiencyItem {
  snapshot_id: string;
  window_start: string;
  window_end: string;
  rsi_log_m_flop_per_week: number | null;
  rsi_log_m_wallclock_per_week: number | null;
  rsi_log_m_per_1k_usd: number | null;
  research_overhead_ratio: number | null;
  total_gpu_cost_usd: number | null;
  operator_api_cost_usd: number | null;
  generated_at: string;
}

export interface TransferDriftCheckItem {
  check_id: string;
  frontier_run_id: string;
  proxy_suite_id: string;
  downstream_suite_id: string;
  spearman_corr_window: number;
  regression_matrix_json: Record<string, unknown>;
  drift_detected: boolean;
  checked_at: string;
}

export interface HeadroomOverviewResponse {
  latest_meta_efficiency: MetaEfficiencyItem | null;
  meta_efficiency_history: MetaEfficiencyItem[];
  latest_transfer_drift: TransferDriftCheckItem | null;
  transfer_drift_checks: TransferDriftCheckItem[];
  resource_summary: Record<string, unknown>[];
  precision_health_summary: Record<string, unknown>[];
  optimizer_efficiency_summary: Record<string, unknown>[];
  corpus_windows: Record<string, unknown>[];
}

export interface IdeaItem {
  idea_id: string;
  title: string;
  description: string;
  axis: string | null;
  source: string;
  priority: number;
  status: string;
  created_at: string;
  processed_at?: string | null;
  [key: string]: unknown;
}

export interface IdeaInboxResponse {
  items: IdeaItem[];
}

export interface CreateIdeaPayload {
  title: string;
  description: string;
  axis?: string;
  source?: string;
  priority?: number;
}

export interface IncidentItem {
  incident_id?: string;
  short_code: string;
  title: string;
  category: string;
  severity?: string;
  status: string;
  symptoms_summary: string;
  affected_components?: string[];
  root_cause?: string | null;
  resolution_summary?: string | null;
  prevention_guard?: string | null;
  occurrence_count?: number;
  first_seen_at?: string;
  resolved_at?: string | null;
  [key: string]: unknown;
}

export interface IncidentsResponse {
  items: IncidentItem[];
}

export interface CreateIncidentPayload {
  title: string;
  category: string;
  symptoms_summary: string;
  affected_components?: string[];
}

export interface ResolveIncidentPayload {
  root_cause: string;
  resolution_summary: string;
  prevention_guard?: string;
}

export interface ConnectorItem {
  node_id?: string;
  id?: string;
  name?: string;
  connector_kind?: string;
  dispatch_mode?: string;
  hardware_sku?: string;
  total_gpus?: number;
  free_gpus?: number;
  health_status?: string;
  status?: string;
  last_heartbeat_at?: string | null;
  weekly_quota_hours?: number | null;
  weekly_quota_used_hours?: number | null;
  [key: string]: unknown;
}

export interface LocalHostInfo {
  cpu_count: number;
  ram_gb: number;
  free_disk_gb: number;
}

export interface ConnectorsResponse {
  connectors: ConnectorItem[];
  local_host: LocalHostInfo;
}

export interface ProviderStatusItem {
  provider_id: string;
  provider_kind?: string;
  default_model?: string;
  billing_mode?: string;
  assigned_roles?: string[];
  status: string;
  detail?: string | null;
  priority?: number;
  quota_window_reset_at?: string | null;
  [key: string]: unknown;
}

export interface ProvidersResponse {
  providers: ProviderStatusItem[];
  role_routing: Record<string, string[]>;
}

export interface NotebookCell {
  cell_type: 'code' | 'markdown';
  source: string;
  outputs?: unknown[];
  execution_count?: number | null;
  [key: string]: unknown;
}

export interface NotebookItem {
  notebook_id: string;
  title: string;
  notebook_kind?: string;
  kernel_target?: string;
  created_by?: string;
  summary?: string | null;
  last_executed_at?: string | null;
  created_at?: string;
  updated_at?: string;
  cell_count?: number;
  [key: string]: unknown;
}

export interface NotebookDetail extends NotebookItem {
  cells: NotebookCell[];
}

export interface NotebooksResponse {
  items: NotebookItem[];
}

export interface CreateNotebookPayload {
  title: string;
  kernel_target?: string;
  cells?: { cell_type: 'code' | 'markdown'; source: string }[];
}

export interface NotebookExecuteResult {
  notebook_id: string;
  cell_index: number;
  stdout: string;
  stderr: string;
  returncode: number;
  elapsed_ms: number;
  outputs: unknown[];
}

export interface NotebookGatewayStatus {
  enabled: boolean;
  gateway_url: string;
  reachable: boolean;
  detail: string;
}

export interface SealedEvalItem {
  audit_id?: string;
  run_id: string;
  step: number;
  sealed_suite_id: string;
  trigger_reason?: string;
  bpb: number;
  log_ppl?: number | null;
  dev_vs_sealed_gap_bpb?: number | null;
  evaluated_at?: string;
  [key: string]: unknown;
}

export interface DivergenceAlertItem {
  alert_id?: string;
  run_id: string;
  sealed_suite_id: string;
  dev_bpb: number;
  sealed_bpb: number;
  gap_delta_bpb: number;
  severity: string;
  acknowledged?: boolean;
  created_at?: string;
  [key: string]: unknown;
}

export interface CredentialStatusItem {
  name: string;
  configured: boolean;
  source: string;
  detail: string;
}

export interface AuthStatusResponse {
  credentials: CredentialStatusItem[];
  human_admin_enabled: boolean;
  tailscale_admin_enabled: boolean;
  tailscale_admin_logins: string[];
  tailscale_login: string | null;
  tailscale_dns_name: string | null;
}

export interface RelayBootstrapRequest {
  worker_id: string;
  connector_kind: string;
  hardware_sku?: string;
  total_gpus?: number;
  session_ttl_sec?: number;
}

export interface RelayBootstrapResponse {
  worker_id: string;
  connector_kind: string;
  token: string;
  expires_at: string;
  scopes: string[];
}

export interface SealedAuditResultsResponse {
  items: SealedEvalItem[];
}

export interface SealedAuditAlertsResponse {
  items: DivergenceAlertItem[];
}

export const EXPERIMENT_AXES = [
  'corpus',
  'kernels',
  'precision_stability',
  'architecture',
  'attention',
  'optimizer_schedule',
  'weight_space',
  'objective_midtrain',
  'posttrain_rlvr',
  'systems_distributed',
  'harness_rsi',
  'composite',
] as const;

export const VERDICT_OPTIONS = [
  'pending',
  'running',
  'confirmed',
  'refuted',
  'inconclusive',
  'invalid',
  'superseded',
] as const;

export const RUN_STATUS_OPTIONS = [
  'queued',
  'awaiting_approval',
  'preflight',
  'running',
  'pruned',
  'completed',
  'failed',
  'preempted',
  'cancelled',
] as const;

export const INCIDENT_CATEGORIES = [
  'runtime_crash',
  'perf_degradation',
  'numerical_instability',
  'kernel_bug',
  'data_pipeline',
  'distributed_nccl',
  'oom_memory',
  'hardware_driver',
  'eval_harness',
  'tooling_infra',
  'other',
] as const;

export const INCIDENT_STATUSES = [
  'open',
  'investigating',
  'mitigated',
  'resolved',
  'wontfix',
  'regressed',
] as const;

export const IDEA_STATUSES = [
  'queued',
  'vetting',
  'accepted',
  'skipped_duplicate',
  'deferred',
] as const;

export type IngestFormat = 'auto' | 'log' | 'json' | 'jsonl' | 'yaml' | 'toml' | 'csv' | 'tsv';
export type DatasetExportFormat = 'zip' | 'jsonl' | 'sft' | 'dpo';

export interface IngestFilePayload {
  filename: string;
  content: string;
  format?: IngestFormat;
}

export interface AutoIngestUploadRequest {
  files: IngestFilePayload[];
  run_id?: string;
  experiment_short_code?: string;
  eval_suite_id?: string;
  axis?: string;
  dry_run?: boolean;
  auto_create_incidents?: boolean;
}

export interface AutoIngestScanPathRequest {
  path: string;
  recursive?: boolean;
  dry_run?: boolean;
  force?: boolean;
  eval_suite_id?: string;
  axis?: string;
}

export interface AutoIngestScanS3Request {
  prefix?: string;
  dry_run?: boolean;
  force?: boolean;
  sync_error_events?: boolean;
}

export interface AutoIngestFileResultItem {
  filename: string;
  detected_format: string;
  run_id: string;
  experiment_short_code: string | null;
  skipped_unchanged: boolean;
  step_metrics_rows: number;
  eval_results_rows: number;
  resource_profile_rows: number;
  loss_anomalies_rows: number;
  incidents_created_or_linked: number;
  error_events_logged: number;
  external_models_upserted: number;
  warnings: string[];
}

export interface AutoIngestResponse {
  dry_run: boolean;
  files_processed: number;
  files_skipped_unchanged: number;
  experiments_created: number;
  experiments_updated: number;
  runs_created: number;
  runs_updated: number;
  step_metrics_written: number;
  eval_results_written: number;
  resource_profiles_written: number;
  loss_anomalies_written: number;
  error_events_logged: number;
  incidents_created_or_linked: number;
  external_models_upserted: number;
  parquet_files_flushed: number;
  affected_run_ids: string[];
  file_results: AutoIngestFileResultItem[];
  warnings: string[];
}

export interface AutoIngestStatusResponse {
  enabled: boolean;
  watch_dirs: string[];
  include_extensions: string[];
  default_eval_suite_id: string;
  auto_create_incidents: boolean;
  tracked_files_count: number;
  state_file: string;
  s3_artifacts_uri?: string;
}

export interface DatasetExportSummaryResponse {
  export_schema_version: string;
  lab_name: string;
  sealed_audit_excluded: boolean;
  total_records: number;
  positive_signals: number;
  negative_signals: number;
  neutral_signals: number;
  sft_examples: number;
  preference_pairs: number;
  experiments_count: number;
  runs_count: number;
  incidents_count: number;
  error_events_count: number;
  anomalies_count: number;
  journal_entries_count: number;
  skeptic_reviews_count: number;
  mcp_tool_traces_count?: number;
  mcp_sessions_count?: number;
  integrity_events_count?: number;
  integrity_findings_count?: number;
  integrity_feedback_count?: number;
  academic_papers_count?: number;
  paper_recommendations_count?: number;
  harness_branches_count?: number;
  harness_credit_outcomes_count?: number;
  raw_telemetry_rows: number;
  counts_by_record_type: Record<string, number>;
  counts_by_polarity: Record<string, number>;
  generated_at: string;
}

export interface DatasetDownloadResult {
  blob: Blob;
  filename: string;
  recordCount: number;
  pairCount: number;
  sha256: string | null;
}

export type ColabOAuthFlowState = 'idle' | 'pending_consent' | 'authenticated' | 'error';

export interface ColabAuthStatus {
  cli_installed: boolean;
  cli_path: string | null;
  cli_version: string | null;
  authenticated: boolean;
  auth_strategy: string;
  email: string | null;
  scopes: string[];
  keychain_backed: boolean;
  usage_summary: string | null;
  oauth_flow_state: ColabOAuthFlowState;
  oauth_auth_url: string | null;
  detail: string;
}

export interface ColabOAuthStartResult {
  started: boolean;
  already_authenticated: boolean;
  auth_url: string | null;
  email: string | null;
  state: 'pending_consent' | 'authenticated' | 'error';
  detail: string;
}

export interface ColabSessionItem {
  session_name: string;
  hardware: string;
  gpu?: string | null;
  tpu?: string | null;
  high_mem?: boolean;
  status: string;
  ssh_host_alias?: string | null;
  ssh_command?: string | null;
  ssh_key_available?: boolean;
  colab_url?: string | null;
  notebook_id?: string | null;
  linked_experiment_id?: string | null;
  linked_run_id?: string | null;
  bootstrap_ok?: boolean | null;
  raw_status?: string;
}

export interface ColabSessionListResponse {
  cli_installed: boolean;
  authenticated: boolean;
  usage_summary: string | null;
  sessions: ColabSessionItem[];
}

export interface StartColabSessionRequest {
  session_name: string;
  gpu?: string | null;
  tpu?: string | null;
  high_mem?: boolean;
  experiment_id?: string | null;
  run_id?: string | null;
  configure_ssh?: boolean;
  bootstrap_export_cell?: boolean;
  create_notebook?: boolean;
}

export interface ExecColabSessionRequest {
  mode?: 'kernel' | 'ssh';
  code_or_command: string;
  notebook_id?: string | null;
  run_id?: string | null;
  eval_suite_id?: string | null;
  ingest_logs?: boolean;
  append_to_notebook?: boolean;
  capture_image?: boolean;
}

export interface ColabExecResponse {
  session_name: string;
  mode: string;
  source: string;
  stdout: string;
  stderr: string;
  returncode: number;
  elapsed_ms: number;
  image_png_base64?: string | null;
  ingested_steps: number;
  ingested_evals: number;
  ingested_incidents: number;
  notebook_id?: string | null;
  cell_index?: number | null;
}

export interface StopColabSessionRequest {
  restart_only?: boolean;
  remove_ssh_config?: boolean;
}

export interface ColabStopSessionResponse {
  session_name: string;
  action: string;
  ok: boolean;
  detail: string;
}

export type RemoteRuntimeMode = 'host' | 'docker';
export type RemoteRuntimeModeOption = 'auto' | RemoteRuntimeMode;

export interface RemoteHostConfigItem {
  host_id: string;
  label: string;
  ssh_target: string;
  port: number;
  hardware_sku: string;
  accelerator_family: string;
  connector_kind: string;
  default_runtime_mode: RemoteRuntimeMode | string;
  docker_image: string | null;
  gpu_count: number;
  work_dir: string;
  allowed_tiers: string[];
}

export interface RemoteSessionItem {
  host_id: string;
  session_name: string;
  ssh_target: string;
  ssh_command: string;
  kernel_target: string;
  runtime_mode: RemoteRuntimeMode;
  docker_container?: string | null;
  docker_image?: string | null;
  hardware_sku: string;
  accelerator_family: string;
  status: string;
  work_dir: string;
  notebook_id?: string | null;
  linked_experiment_id?: string | null;
  linked_run_id?: string | null;
  bootstrap_ok?: boolean | null;
  pid?: number | null;
  created_at?: string | null;
}

export interface RemoteHostListResponse {
  configured_hosts: RemoteHostConfigItem[];
  sessions: RemoteSessionItem[];
}

export interface TenstorrentDeviceTelemetryItem {
  device_index: number;
  board_id?: string | null;
  aiclk_mhz?: number | null;
  tdp_watts?: number | null;
  tdc_amps?: number | null;
  asic_temp_c?: number | null;
  fan_rpm?: number | null;
  ddr_status?: string | null;
  enabled_tensix_cols?: number | null;
}

export interface RemoteHostProbeResponse {
  host_id: string;
  label: string;
  ssh_target: string;
  port: number;
  reachable: boolean;
  hostname?: string | null;
  tailscale_ip?: string | null;
  os_pretty?: string | null;
  kernel?: string | null;
  cpu_model?: string | null;
  cpu_cores?: number | null;
  ram_total_gb?: number | null;
  ram_available_gb?: number | null;
  disk_total_gb?: number | null;
  disk_free_gb?: number | null;
  hardware_sku: string;
  accelerator_family: string;
  connector_kind: string;
  default_runtime_mode: RemoteRuntimeMode | string;
  docker_image?: string | null;
  docker_available: boolean;
  docker_image_present: boolean;
  tenstorrent_devices: string[];
  tenstorrent_driver: string | null;
  tenstorrent_telemetry: TenstorrentDeviceTelemetryItem[];
  nvidia_gpus: string[];
  active_sessions: string[];
  latency_ms?: number | null;
  detail: string;
}

export interface StartRemoteSessionRequest {
  host_id: string;
  session_name: string;
  runtime_mode?: RemoteRuntimeModeOption;
  docker_image?: string | null;
  experiment_id?: string | null;
  run_id?: string | null;
  bootstrap_export_cell?: boolean;
  create_notebook?: boolean;
}

export interface ExecRemoteSessionRequest {
  mode?: 'kernel' | 'shell';
  code_or_command: string;
  in_container?: boolean | null;
  notebook_id?: string | null;
  run_id?: string | null;
  eval_suite_id?: string | null;
  timeout_sec?: number;
  ingest_logs?: boolean | null;
  append_to_notebook?: boolean;
  capture_image?: boolean;
}

export interface RemoteExecResponse {
  host_id: string;
  session_name: string;
  mode: string;
  runtime_mode?: RemoteRuntimeMode | string;
  source: string;
  stdout: string;
  stderr: string;
  returncode: number;
  elapsed_ms: number;
  image_png_base64?: string | null;
  ingested_steps: number;
  ingested_evals: number;
  ingested_incidents: number;
  notebook_id?: string | null;
  cell_index?: number | null;
}

export interface StopRemoteSessionRequest {
  restart_only?: boolean;
}

export interface RemoteStopSessionResponse {
  host_id: string;
  session_name: string;
  action: string;
  ok: boolean;
  detail: string;
}

export type LightningOAuthFlowState = 'idle' | 'pending_consent' | 'authenticated' | 'error';
export type LightningAuthSource = 'keychain' | 'api_key' | 'file' | 'none';

export interface LightningAuthStatus {
  cli_installed: boolean;
  cli_path: string | null;
  cli_version: string | null;
  authenticated: boolean;
  auth_source: LightningAuthSource | string;
  username: string | null;
  email: string | null;
  user_id: string | null;
  teamspace: string | null;
  keychain_backed: boolean;
  expires_at: string | null;
  oauth_flow_state: LightningOAuthFlowState;
  oauth_auth_url: string | null;
  needs_return_code?: boolean;
  detail: string;
}

export interface LightningOAuthStartResult {
  started: boolean;
  already_authenticated: boolean;
  auth_url: string | null;
  username: string | null;
  email: string | null;
  state: 'pending_consent' | 'authenticated' | 'error';
  needs_return_code?: boolean;
  detail: string;
}

export interface LightningStudioItem {
  studio_name: string;
  studio_id?: string | null;
  teamspace?: string | null;
  machine: string;
  interruptible?: boolean;
  status: string;
  public_ip?: string | null;
  ssh_host_alias?: string | null;
  ssh_command?: string | null;
  studio_url?: string | null;
  notebook_id?: string | null;
  linked_experiment_id?: string | null;
  linked_run_id?: string | null;
  bootstrap_ok?: boolean | null;
  raw_status?: string;
}

export interface LightningStudioListResponse {
  cli_installed: boolean;
  authenticated: boolean;
  username: string | null;
  email: string | null;
  teamspace: string | null;
  studios: LightningStudioItem[];
}

export interface StartLightningStudioRequest {
  studio_name: string;
  machine?: string;
  teamspace?: string | null;
  interruptible?: boolean;
  experiment_id?: string | null;
  run_id?: string | null;
  configure_ssh?: boolean;
  bootstrap_export_cell?: boolean;
  create_notebook?: boolean;
}

export interface SwitchLightningMachineRequest {
  machine: string;
  interruptible?: boolean | null;
}

export interface ExecLightningStudioRequest {
  mode?: 'kernel_exec' | 'studio_run' | 'ssh_exec' | 'kernel' | 'ssh';
  code_or_command: string;
  notebook_id?: string | null;
  run_id?: string | null;
  eval_suite_id?: string | null;
  timeout_sec?: number;
  ingest_logs?: boolean | null;
  append_to_notebook?: boolean;
  capture_image?: boolean;
}

export interface LightningExecResponse {
  studio_name: string;
  mode: string;
  source: string;
  stdout: string;
  stderr: string;
  returncode: number;
  elapsed_ms: number;
  image_png_base64?: string | null;
  ingested_steps: number;
  ingested_evals: number;
  ingested_incidents: number;
  notebook_id?: string | null;
  cell_index?: number | null;
}

export interface StopLightningStudioRequest {
  restart_only?: boolean;
  remove_ssh_config?: boolean;
}

export interface LightningStopStudioResponse {
  studio_name: string;
  action: string;
  ok: boolean;
  detail: string;
}

export type IntegritySeverity = 'critical' | 'warning' | 'info';
export type IntegrityLayer = 'static' | 'dynamic' | 'learned';
export type IntegrityCategory =
  | 'physics'
  | 'telemetry_consistency'
  | 'claim_vs_data'
  | 'methodology'
  | 'provenance'
  | 'cherry_picking'
  | 'fabrication'
  | 'learned_baseline'
  | 'custom_rule';
export type TrustStatus = 'verified' | 'flagged' | 'suspect';
export type IntegrityFeedbackVerdict = 'confirmed_catch' | 'false_positive' | 'acknowledged';
export type IntegrityEntityType = 'run' | 'experiment' | 'archive';
export type CustomRuleOperator =
  | 'lt'
  | 'lte'
  | 'gt'
  | 'gte'
  | 'eq'
  | 'ne'
  | 'contains'
  | 'not_contains';
export type CustomRuleTarget = 'run' | 'experiment';

export const INTEGRITY_CATEGORIES: readonly IntegrityCategory[] = [
  'physics',
  'telemetry_consistency',
  'claim_vs_data',
  'methodology',
  'provenance',
  'cherry_picking',
  'fabrication',
  'learned_baseline',
  'custom_rule',
] as const;

export const CUSTOM_RULE_OPERATORS: readonly CustomRuleOperator[] = [
  'lt',
  'lte',
  'gt',
  'gte',
  'eq',
  'ne',
  'contains',
  'not_contains',
] as const;

export interface DistributionProfile {
  n_samples: number;
  mean: number;
  std: number;
  median: number;
  mad: number;
  p05: number;
  p95: number;
  min_val: number;
  max_val: number;
}

export interface RuleCalibration {
  rule_id: string;
  true_positives: number;
  false_positives: number;
  acknowledged: number;
  precision: number;
  threshold_scale: number;
  last_updated_at?: string | null;
}

export interface CustomIntegrityRule {
  rule_id: string;
  title: string;
  target: CustomRuleTarget;
  field_name: string;
  operator: CustomRuleOperator;
  threshold_value: number | string | boolean;
  severity: IntegritySeverity;
  when_axis?: string | null;
  when_verdict?: string | null;
  when_tier?: string | null;
  rationale: string;
  enabled: boolean;
  created_by: string;
  created_at: string;
}

export interface IntegrityFeedbackRecord {
  feedback_id: string;
  finding_id: string;
  rule_id: string;
  entity_type: IntegrityEntityType;
  entity_id: string;
  verdict: IntegrityFeedbackVerdict;
  note: string;
  recorded_by: string;
  recorded_at: string;
}

export interface LearnedProjectModel {
  schema_version: string;
  updated_at: string;
  total_scans_learned: number;
  verified_runs_fitted: number;
  bytes_per_token_profile: DistributionProfile | null;
  flops_ratio_by_axis: Record<string, DistributionProfile>;
  log_m_flop_by_axis: Record<string, DistributionProfile>;
  mfu_by_sku: Record<string, DistributionProfile>;
  gpu_hr_per_e18_flops_by_sku: Record<string, DistributionProfile>;
  rule_calibrations: Record<string, RuleCalibration>;
  dismissed_finding_ids: Record<string, IntegrityFeedbackVerdict>;
  feedback_history: IntegrityFeedbackRecord[];
  custom_rules: CustomIntegrityRule[];
}

export interface IntegrityFindingItem {
  finding_id: string;
  rule_id: string;
  category: IntegrityCategory | string;
  layer: IntegrityLayer;
  severity: IntegritySeverity;
  entity_type: IntegrityEntityType;
  entity_id: string;
  short_code: string | null;
  title: string;
  summary: string;
  claimed_value: string | null;
  observed_value: string | null;
  evidence: Record<string, unknown>;
  remediation: string;
  rule_precision: number;
  dismissed_as: IntegrityFeedbackVerdict | null;
}

export interface EntityIntegritySummary {
  entity_type: 'run' | 'experiment';
  entity_id: string;
  short_code: string | null;
  label: string;
  trust_status: TrustStatus;
  trust_score: number;
  critical_count: number;
  warning_count: number;
  info_count: number;
  findings: IntegrityFindingItem[];
}

export interface OperatorReliabilityItem {
  actor: string;
  experiments_count: number;
  runs_count: number;
  verified_entities: number;
  flagged_entities: number;
  suspect_entities: number;
  critical_findings: number;
  warning_findings: number;
  mean_trust_score: number;
}

export interface IntegrityLayerCounts {
  static?: number;
  dynamic?: number;
  learned?: number;
  [key: string]: number | undefined;
}

export interface IntegrityReportResponse {
  generated_at: string;
  overall_trust_score: number;
  total_experiments_audited: number;
  total_runs_audited: number;
  verified_count: number;
  flagged_count: number;
  suspect_count: number;
  critical_count: number;
  warning_count: number;
  info_count: number;
  dismissed_count: number;
  counts_by_rule: Record<string, number>;
  counts_by_category: Record<string, number>;
  counts_by_layer: IntegrityLayerCounts;
  persisted_alert_ids: string[];
  findings: IntegrityFindingItem[];
  run_summaries: Record<string, EntityIntegritySummary>;
  experiment_summaries: Record<string, EntityIntegritySummary>;
  operator_reliability: OperatorReliabilityItem[];
  learned_model: LearnedProjectModel;
}

export interface IntegrityReportQueryParams {
  include_info?: boolean;
  include_dismissed?: boolean;
  learn?: boolean;
  limit?: number;
}

export interface IntegrityScanRequest {
  include_info?: boolean;
  include_dismissed?: boolean;
  persist_alerts?: boolean;
  learn?: boolean;
  limit_findings?: number;
}

export interface IntegrityFeedbackRequest {
  finding_id: string;
  rule_id: string;
  entity_type: IntegrityEntityType;
  entity_id: string;
  verdict: IntegrityFeedbackVerdict;
  note?: string;
  recorded_by?: string;
}

export interface IntegrityFeedbackResponse {
  feedback: IntegrityFeedbackRecord;
  learned_model: LearnedProjectModel;
}

export interface TeachIntegrityRuleRequest {
  rule_id: string;
  title: string;
  target: CustomRuleTarget;
  field_name: string;
  operator: CustomRuleOperator;
  threshold_value: number | string | boolean;
  severity?: IntegritySeverity;
  when_axis?: string | null;
  when_verdict?: string | null;
  when_tier?: string | null;
  rationale?: string;
  enabled?: boolean;
  created_by?: string;
}

export interface TeachIntegrityRuleResponse {
  rule: CustomIntegrityRule;
  learned_model: LearnedProjectModel;
}

export interface DeleteIntegrityRuleResponse {
  rule_id: string;
  deleted: boolean;
  learned_model: LearnedProjectModel;
}

export interface ApprovalRequestItem {
  approval_id: string;
  request_kind: string;
  experiment_id: string | null;
  experiment_short_code: string | null;
  run_id: string | null;
  estimated_gpu_hours: number | null;
  summary: string;
  evidence_json: Record<string, unknown>;
  integrity_blocked: boolean;
  status: 'pending' | 'approved' | 'rejected' | 'expired' | string;
  decided_by: string | null;
  decision_note: string | null;
  created_at: string;
  expires_at: string | null;
}

export interface ApprovalListResponse {
  pending_count: number;
  approvals: ApprovalRequestItem[];
}

export interface ApprovalDecisionRequest {
  decision: 'approved' | 'rejected';
  decided_by?: string;
  note?: string;
  execute_action?: boolean;
  open_graduation_pr?: boolean;
  head_branch?: string | null;
}

export interface GraduationPrRequest {
  run_id: string;
  experiment_id_or_code?: string | null;
  head_branch?: string | null;
  base_branch?: string | null;
  draft?: boolean;
}

export interface GraduationPrResponse {
  opened: boolean;
  repo: string | null;
  pr_number: number | null;
  pr_url: string | null;
  head_branch: string | null;
  base_branch: string | null;
  integrity_trust_status: string | null;
  integrity_trust_score: number | null;
  error: string | null;
}

export interface ApprovalDecisionResponse {
  approval: ApprovalRequestItem;
  action_executed: boolean;
  promoted_anchor_id: string | null;
  promotion_reason: string | null;
  graduation_pr: GraduationPrResponse | null;
  webhook_delivered: boolean;
}

export interface NotificationStatusResponse {
  enabled: boolean;
  configured: boolean;
  endpoint_masked: string | null;
  webhook_format: string;
  resolved_format: string;
  signing_configured: boolean;
  webhook_url_env: string;
  events: Record<string, boolean>;
  github_auto_open_graduation_prs: boolean;
  github_target_recipe_repo: string;
}

export interface WebhookTestRequest {
  title?: string;
  message?: string;
}

export interface WebhookDeliveryResponse {
  event_kind: string;
  delivered: boolean;
  skipped_reason: string | null;
  status_code: number | null;
  format_used: string;
  endpoint_masked: string | null;
  error: string | null;
  sent_at: string;
}

export type ArxivFocusPreset =
  | 'compute_multipliers'
  | 'optimizers_muon_soap'
  | 'attention_ssm_mla'
  | 'fp8_fp4_precision'
  | 'gpu_triton_kernels'
  | 'data_curation_curriculum'
  | 'architecture_moe'
  | 'weight_space_merging';

export interface LiteraturePresetItem {
  preset_id: ArxivFocusPreset | string;
  label: string;
  description: string;
  categories: string[];
}

export interface LiteraturePresetsResponse {
  presets: LiteraturePresetItem[];
}

export interface ComputeMultiplierSignal {
  category: string;
  matched_terms: string[];
  quantitative_claims: string[];
  score: number;
}

export interface PaperSectionExtract {
  section_title: string;
  content: string;
}

export interface AcademicPaperRecord {
  schema_version?: string;
  paper_id: string;
  arxiv_id: string | null;
  source_kind: string;
  external_url: string;
  pdf_url: string | null;
  ar5iv_url: string | null;
  title: string;
  abstract: string;
  authors: string[];
  categories: string[];
  published_at: string | null;
  axis_tags: string[];
  mechanism_tags: string[];
  compute_multiplier_signals: ComputeMultiplierSignal[];
  compute_multiplier_score: number;
  quantitative_claims: string[];
  hf_upvotes: number | null;
  extracted_sections: PaperSectionExtract[];
  distilled_hypotheses: Array<Record<string, unknown>>;
  search_queries: string[];
  ingested_at: string;
  updated_at: string;
}

export interface PaperListResponse {
  count: number;
  papers: AcademicPaperRecord[];
}

export interface ArxivSearchRequest {
  query?: string;
  focus?: ArxivFocusPreset | null;
  categories?: string[] | null;
  arxiv_ids?: string[] | null;
  include_hf_daily?: boolean;
  max_results?: number;
  sort_by?: 'relevance' | 'submittedDate' | 'lastUpdatedDate';
  min_multiplier_score?: number;
  persist?: boolean;
}

export interface ArxivSearchResponse {
  arxiv_query: string;
  focus: string | null;
  source: string;
  fetched_count: number;
  stored_new_count: number;
  updated_count: number;
  papers: AcademicPaperRecord[];
}

export interface PaperRecommendationRecord {
  schema_version?: string;
  recommendation_id: string;
  kind: 'single_paper' | 'cross_paper_combo' | 'paper_x_archive';
  source_paper_ids: string[];
  source_paper_titles: string[];
  source_experiment_ids: string[];
  title: string;
  hypothesis: string;
  target_axis: string;
  diff_categories: string[];
  multiplier_mechanism: string;
  synergy_rationale: string;
  interaction_risks: string[];
  expected_multiplier_hint: string;
  compute_multiplier_score: number;
  headroom_alignment_score: number;
  novelty_score: number;
  overall_score: number;
  prior_art_classification: string;
  closest_experiment_short_code: string | null;
  linked_idea_id: string | null;
  linked_experiment_id: string | null;
  status: 'proposed' | 'queued' | 'dismissed';
  created_by: string;
  created_at: string;
  updated_at: string;
}

export interface PaperRecommendRequest {
  goal?: string;
  focus?: ArxivFocusPreset | null;
  target_axis?: string | null;
  include_live_search?: boolean;
  max_live_results?: number;
  top_k?: number;
  persist?: boolean;
}

export interface PaperSynthesizeRequest {
  paper_ids?: string[] | null;
  goal?: string;
  target_axes?: string[] | null;
  combine_with_archive?: boolean;
  max_combos?: number;
  use_llm?: boolean;
  enqueue_to_inbox?: boolean;
}

export interface PaperRecommendationBatchResponse {
  goal: string;
  focus: string | null;
  top_headroom_axes: string[];
  saturated_axes: string[];
  candidate_papers_evaluated: number;
  recommendations: PaperRecommendationRecord[];
}

export interface PaperRecommendationListResponse {
  count: number;
  recommendations: PaperRecommendationRecord[];
  kind_filter: string | null;
  status_filter: string | null;
}

// ---------------------------------------------------------------------------
// Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols
// ---------------------------------------------------------------------------

export type HarnessScope = 'planning' | 'integrity' | 'modeling' | 'literature' | 'all';
export type GateDirection = 'raise' | 'keep' | 'lower';
export type HarnessBranchDecision = 'pending' | 'accepted' | 'rejected' | 'grafted' | 'rolled_back';

export interface HarnessGateExpectation {
  direction: GateDirection;
  size: string;
  why: string;
}

export interface HarnessChangeManifest {
  mechanism: string;
  change: string;
  components: string[];
  expected: Record<string, HarnessGateExpectation>;
}

export interface HarnessGateCreditOutcome {
  gate: string;
  expected_direction: GateDirection;
  expected_size: string;
  baseline_value: number | null;
  candidate_value: number | null;
  observed_delta: number | null;
  pooled_se: number | null;
  matched: boolean | null;
  note: string;
}

export interface HarnessGuardViolation {
  code: string;
  path: string;
  severity: 'error' | 'warning';
  detail: string;
}

export interface HarnessGuardReport {
  passed: boolean;
  violations: HarnessGuardViolation[];
  guard_markdown: string;
  scanned_files: number;
  total_bytes: number;
  max_float_constants_found: number;
}

export interface ShuffledTargetAuditReport {
  passed: boolean;
  script_path: string;
  audit_mode: 'score_candidates' | 'fit_and_score' | 'skipped';
  n_samples: number;
  n_shuffles: number;
  real_spearman: number | null;
  id_invariance_max_diff: number;
  id_invariance_passed: boolean;
  max_abs_shuffled_spearman: number | null;
  mean_abs_shuffled_spearman: number | null;
  prior_limit: number;
  reason: string;
  error: string | null;
}

export interface StatisticalGateSummary {
  gate: string;
  n_incumbent: number;
  n_candidate: number;
  paired: boolean;
  higher_is_better: boolean;
  incumbent_mean: number;
  candidate_mean: number;
  delta: number;
  pooled_se: number;
  z_score: number;
  clears_one_se: boolean;
  incumbent_reliable_pass: boolean;
  candidate_lost_reliable_gate: boolean;
  shadow_twin_mean: number | null;
  shadow_twin_delta: number | null;
}

export interface PairedReplayVerdict {
  passed: boolean;
  primary_gate: string;
  primary_delta: number;
  primary_se: number;
  primary_z: number;
  min_se_multiple: number;
  clears_one_se: boolean;
  regressed_reliable_gates: string[];
  gate_summaries: StatisticalGateSummary[];
  credit_outcomes: HarnessGateCreditOutcome[];
  credit_accuracy: number | null;
  is_duplicate_digest: boolean;
  reason: string;
}

export interface HarnessActiveVersion {
  schema_version: string;
  version_id: string;
  parent_version_id: string | null;
  digest: string;
  scope: HarnessScope;
  status: string;
  source_branch_id: string | null;
  operator_version_id: string | null;
  files: Record<string, string>;
  created_by: string;
  created_at: string;
}

export interface HarnessVersionSummary {
  version_id: string;
  parent_version_id: string | null;
  digest: string;
  scope: HarnessScope;
  status: string;
  source_branch_id: string | null;
  operator_version_id: string | null;
  file_count: number;
  created_by: string;
  created_at: string;
}

export interface HarnessBranchItem {
  schema_version: string;
  branch_id: string;
  parent_version_id: string;
  parent_digest: string;
  candidate_digest: string;
  scope: HarnessScope;
  changed_files: string[];
  reverted_out_of_scope_files: string[];
  unified_diff: string;
  change_manifest: HarnessChangeManifest;
  guard_report: HarnessGuardReport | null;
  shuffled_audit: { passed: boolean; audits: ShuffledTargetAuditReport[] } | null;
  replay_report: PairedReplayVerdict | null;
  credit_assignment: HarnessGateCreditOutcome[];
  credit_accuracy: number | null;
  decision: HarnessBranchDecision;
  decision_reason: string;
  is_duplicate_digest: boolean;
  duplicate_of_branch_id: string | null;
  grafted_from_branches: string[];
  promoted_version_id: string | null;
  created_by: string;
  created_at: string;
  decided_at: string | null;
}

export interface HarnessBottleneckDiagnosis {
  recommended_scope: HarnessScope;
  binding_signal: string;
  summary: string;
  metrics: Record<string, unknown>;
  suggested_evidence_refs: string[];
}

export interface ProtocolFreezeItem {
  schema_version: string;
  campaign_id: string;
  protocol_digest: string;
  harness_version_id: string;
  harness_digest: string;
  config_digest: string;
  component_digests: Record<string, string>;
  notes: string;
  created_by: string;
  created_at: string;
}

export interface ProtocolVerificationResponse {
  campaign_id: string;
  exists: boolean;
  matched: boolean;
  allow_protocol_change: boolean;
  expected_protocol_digest: string | null;
  current_protocol_digest: string | null;
  drifted_components: string[];
  detail: string;
}

export interface HarnessStateResponse {
  active_version: HarnessActiveVersion;
  versions: HarnessVersionSummary[];
  branches: HarnessBranchItem[];
  branch_counts: Record<string, number>;
  scopes: Record<string, string[]>;
  bottleneck: HarnessBottleneckDiagnosis;
  credit_calibration_accuracy: number | null;
  credit_outcomes_scored: number;
  protocols: ProtocolFreezeItem[];
}

export interface HarnessProposeRequest {
  scope: HarnessScope;
  file_updates: Record<string, string>;
  deleted_files?: string[];
  mechanism: string;
  change: string;
  components?: string[];
  expected: Record<string, HarnessGateExpectation>;
  created_by?: string;
  parent_version_id?: string | null;
  forbidden_tokens?: string[];
  run_shuffled_audit?: boolean;
}

export interface HarnessProposeResponse {
  accepted_for_replay: boolean;
  branch: HarnessBranchItem;
  manifest_problems: string[];
  guard_report: HarnessGuardReport | null;
  shuffled_audits: ShuffledTargetAuditReport[];
  reason: string;
}

export interface HarnessGateObservationRequest {
  gate: string;
  incumbent_scores: number[];
  candidate_scores: number[];
  higher_is_better?: boolean;
  reliable_pass_threshold?: number | null;
  shadow_twin_scores?: number[] | null;
}

export interface HarnessReplayResponse {
  verdict: PairedReplayVerdict;
  branch: HarnessBranchItem;
}

export interface HarnessGraftResponse {
  succeeded: boolean;
  branch: HarnessBranchItem | null;
  conflicting_files: string[];
  merged_files: string[];
  reason: string;
}

export interface LookaheadBudgetResponse {
  affordable: boolean;
  worst_case_gpu_hours: number;
  worst_case_api_cost_usd: number;
  daily_api_cost_used_usd: number;
  max_daily_api_cost_usd: number;
  reasons: string[];
  warnings: string[];
}

export interface CptLineageGainItem {
  base_checkpoint_id: string;
  eval_suite_id: string;
  baseline_run_id: string;
  winning_run_id: string;
  stage_m_flop: number;
  best_bpb: number;
  baseline_best_bpb: number;
  step0_bpb: number | null;
  delta_from_step0_bpb: number | null;
  winning_stage_flops_at_target: number | null;
  baseline_stage_flops_at_target: number | null;
  run_count: number;
}

export interface RecursionStageOutcomeItem {
  stage: string;
  status: 'ok' | 'skipped' | 'error';
  count: number;
  summary: string;
  details: Record<string, unknown>;
}

export type RecursionPromotionMode = 'auto_quorum' | 'stage_only';

export interface CheckBalanceResultItem {
  check_id: string;
  scope: string;
  passed: boolean;
  blocking: boolean;
  summary: string;
  metrics: Record<string, unknown>;
}

export interface PredictionCalibrationItem {
  n_scored: number;
  mae_m_flop: number | null;
  mean_bias_m_flop: number | null;
  bias_by_axis: Record<string, number>;
}

export interface IdeaSourceHitRateItem {
  source: string;
  total_decided: number;
  confirmed: number;
  refuted: number;
  hit_rate: number;
  priority_adjustment: number;
}

export interface OosRankerAuditItem {
  k_folds: number;
  n_samples: number;
  incumbent_oos: number;
  candidate_oos: number;
  oos_delta: number;
  oos_se: number;
  oos_z: number;
  in_sample_delta: number;
  overfit_gap: number;
  temporal_oos_delta?: number | null;
  permutation_p_value?: number | null;
  n_permutations?: number;
  deterministic_verified: boolean;
  id_invariance_max_diff: number;
  order_invariance_max_diff?: number;
  adversarial_inputs_passed?: boolean;
  shadow_rank_spearman: number | null;
  shadow_top1_changed: boolean;
}

export interface LedgerIntegrityReportItem {
  total_records: number;
  chained_records: number;
  legacy_unchained_records: number;
  chain_valid: boolean;
  broken_links: string[];
  tampered_record_ids: string[];
  external_transitions: number;
  latest_record_hash: string;
}

export interface DeterminismAuditReportItem {
  verified_at: string;
  all_passed: boolean;
  snapshot_digest: string;
  ledger: LedgerIntegrityReportItem;
  harness_versions_checked: number;
  harness_digests_verified: boolean;
  corrupted_harness_versions: string[];
  active_script_verified: boolean;
  two_pass_replay_identical: boolean;
  checks: CheckBalanceResultItem[];
  summary: string;
}

export interface RecursionCycleItem {
  schema_version: string;
  cycle_id: string;
  started_at: string;
  completed_at: string;
  trigger: 'manual_api' | 'mcp' | 'daemon_tick' | 'scheduler' | 'cli';
  dry_run: boolean;
  promotion_mode?: RecursionPromotionMode;
  input_snapshot_digest?: string;
  output_snapshot_digest?: string;
  prev_cycle_hash?: string;
  record_hash?: string;
  noop_skipped?: boolean;
  external_mutation_detected?: boolean;
  harness_version_before: string;
  harness_version_after: string;
  auto_ingested_files: number;
  runs_skeptic_audited: number;
  cpt_gains_detected: CptLineageGainItem[];
  ideas_outcome_closed?: number;
  ideas_synthesized: number;
  ideas_skipped_duplicate: number;
  ideas_reranked: number;
  memory_distilled: boolean;
  memory_branch_id: string | null;
  memory_promoted: boolean;
  guardrails_distilled?: boolean;
  guardrails_branch_id?: string | null;
  guardrails_promoted?: boolean;
  ranker_evolved: boolean;
  ranker_branch_id: string | null;
  ranker_promoted: boolean;
  prediction_calibration?: PredictionCalibrationItem | null;
  idea_source_hit_rates?: IdeaSourceHitRateItem[];
  oos_ranker_audit?: OosRankerAuditItem | null;
  checks_and_balances?: CheckBalanceResultItem[];
  approval_requests_created?: string[];
  integrity_calibrations: number;
  custom_rules_mined: number;
  harness_rolled_back: boolean;
  rollback_target_version: string | null;
  literature_items_ingested: number;
  dynamic_literature_queries: string[];
  stages: RecursionStageOutcomeItem[];
  warnings: string[];
  errors: string[];
}

export interface ActiveHarnessGuidanceItem {
  version_id: string;
  digest: string;
  scope: string;
  system_prompt_excerpt: string;
  distilled_memory: string[];
  guardrails: string[];
  has_idea_ranker: boolean;
}

export interface RecursionCycleRequest {
  dry_run?: boolean;
  promotion_mode?: RecursionPromotionMode;
  skip_if_unchanged?: boolean;
  auto_ingest?: boolean;
  close_runs?: boolean;
  synthesize_ideas?: boolean;
  distill_memory?: boolean;
  distill_guardrails?: boolean;
  evolve_ranker?: boolean;
  calibrate_integrity?: boolean;
  rerank_inbox?: boolean;
  sync_literature?: boolean;
  rollback_watchdog?: boolean;
  max_skeptic_backfill?: number;
  max_ideas_to_spawn?: number;
  k_folds?: number;
  max_overfit_gap?: number;
}

export interface RecursionSchedulerStatusItem {
  running: boolean;
  interval_sec: number;
  cycles_completed: number;
  last_started_at: string | null;
  last_completed_at: string | null;
  last_cycle_id: string | null;
  last_error: string | null;
  options: RecursionCycleRequest;
}

export interface RecursionGovernanceSummary {
  default_promotion_mode?: RecursionPromotionMode;
  promotions_last_24h?: number;
  max_promotions_per_24h?: number;
  max_ranker_overfit_gap?: number;
  max_ranker_permutation_p?: number;
  rollback_cooldown_hours?: number;
  rollback_cooldown_active?: boolean;
  rollback_cooldown_cycle_id?: string | null;
  max_harness_total_bytes?: number;
  harness_digests_verified?: boolean;
  corrupted_harness_versions?: string[];
  frozen_protocol_count?: number;
  frozen_campaigns?: string[];
  ledger_integrity?: LedgerIntegrityReportItem;
}

export interface RecursionStatusResponse {
  as_of: string;
  input_snapshot_digest?: string;
  active_harness: ActiveHarnessGuidanceItem;
  bottleneck: HarnessBottleneckDiagnosis;
  scheduler: RecursionSchedulerStatusItem;
  pending_signals: {
    unaudited_completed_runs: number;
    queued_ideas: number;
    open_incidents: number;
    decided_experiments: number;
    ranker_training_samples: number;
    cpt_lineage_pairs: number;
    distilled_memory_bullets: number;
    guardrail_bullets?: number;
    harness_versions_count: number;
    harness_branches_count: number;
    integrity_feedback_count: number;
    custom_integrity_rules: number;
  };
  governance?: RecursionGovernanceSummary;
  prediction_calibration?: PredictionCalibrationItem | null;
  idea_source_hit_rates?: IdeaSourceHitRateItem[];
  cpt_lineage_gains: CptLineageGainItem[];
  dynamic_literature_queries: string[];
  recent_cycles: RecursionCycleItem[];
}

export interface RecursionSchedulerConfigureRequest extends Omit<RecursionCycleRequest, 'dry_run'> {
  enabled?: boolean;
  interval_sec?: number;
}
