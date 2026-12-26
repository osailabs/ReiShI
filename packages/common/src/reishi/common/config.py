"""Strictly typed configuration loader for ReiShI (`config/reishi.toml` + env secrets)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.auth import (
    CredentialStatus,
    LocalSecretStore,
    ResolvedCredential,
    resolve_credential,
)
from reishi.common.enums import ConnectorKind, ProviderKind, RunTier, StorageMode


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AuthConfig(_StrictModel):
    auto_generate_local_secrets: bool = True
    allow_cli_oauth_discovery: bool = True
    trust_tailscale_proxy_headers: bool = False
    tailscale_admin_logins: list[str] = Field(default_factory=list)


class ProfileConfig(_StrictModel):
    mode: StorageMode = StorageMode.LOCAL
    lab_name: str = "osailabs"
    autonomous_mode: bool = True


class TargetRepoConfig(_StrictModel):
    repo_url: str = "https://github.com/osailabs/model1-recipe.git"
    local_checkout: str = "../model1-recipe"
    default_branch: str = "main"
    experiment_sandbox_dir: str = "experiments"
    layering_check_cmd: str = "uv run python tools/check_layering.py"
    kernel_parity_module: str = "model1.kernels.parity"
    eval_submodules: list[str] = Field(
        default_factory=lambda: ["evals/pretrain-eval", "evals/general-eval", "evals/sft-eval"]
    )


class HuggingFaceConfig(_StrictModel):
    org: str = "OSAILABS"
    token_env: str = "HF_TOKEN"
    auto_backfill_on_init: bool = True
    quality_classifier_repo: str = "OSAILABS/model1-quality-classifier-v1"
    pretrain_dataset_repos: list[str] = Field(default_factory=list)


class GitHubConfig(_StrictModel):
    org: str = "osailabs"
    token_env: str = "GITHUB_TOKEN"
    target_recipe_repo: str = "osailabs/model1-recipe"
    auto_open_graduation_prs: bool = False


class EphemeralRelayConfig(_StrictModel):
    enabled: bool = True
    relay_url: str = ""
    worker_token_ttl_sec: int = Field(default=43200, gt=0)
    preempt_handoff_margin_sec: int = Field(default=600, gt=0)


class ColabConnectorConfig(_StrictModel):
    enabled: bool = True
    allowed_tiers: list[RunTier] = Field(
        default_factory=lambda: [
            RunTier.T0_PROBE,
            RunTier.OPT_LR_SWEEP,
            RunTier.T1_PROXY,
            RunTier.WEIGHT_META_TRAIN,
        ]
    )
    checkpoint_interval_sec: int = Field(default=600, gt=0)
    auth_strategy: Literal["oauth2", "adc"] = "oauth2"
    cli_binary: str = "colab"
    auto_configure_ssh: bool = True
    auto_ingest_logs: bool = True
    default_gpu: str = "T4"
    ssh_config_path: str = "~/.ssh/config"


class KaggleConnectorConfig(_StrictModel):
    enabled: bool = True
    allowed_tiers: list[RunTier] = Field(
        default_factory=lambda: [
            RunTier.T0_PROBE,
            RunTier.OPT_LR_SWEEP,
            RunTier.WEIGHT_META_TRAIN,
        ]
    )
    default_weekly_gpu_quota_hours: float = Field(default=30.0, gt=0.0)
    checkpoint_interval_sec: int = Field(default=600, gt=0)


class LightningConnectorConfig(_StrictModel):
    """Official Lightning AI CLI / Studios integration with OAuth keychain, SSH, and live notebooks."""

    enabled: bool = True
    cli_binary: str = "lightning"
    default_teamspace: str = ""
    default_machine: str = "T4"
    default_interruptible: bool = False
    use_keychain: bool = True
    auto_configure_ssh: bool = True
    auto_ingest_logs: bool = True
    ssh_config_path: str = "~/.ssh/config"
    api_key_env: str = "LIGHTNING_API_KEY"
    allowed_tiers: list[RunTier] = Field(
        default_factory=lambda: [
            RunTier.T0_KERNEL_BENCH,
            RunTier.T0_PROBE,
            RunTier.OPT_LR_SWEEP,
            RunTier.T1_PROXY,
            RunTier.T2_SWEEP,
            RunTier.WEIGHT_META_TRAIN,
        ]
    )


class RemoteSshHostConfig(_StrictModel):
    """Colab-style persistent notebook & training host accessed over Tailscale/OpenSSH."""

    enabled: bool = True
    ssh_target: str = Field(min_length=1)
    port: int = Field(default=22, ge=1, le=65535)
    label: str = ""
    hardware_sku: str = "1xCPU"
    accelerator_family: Literal["tenstorrent", "nvidia_gpu", "amd_gpu", "cpu"] = "cpu"
    connector_kind: ConnectorKind = ConnectorKind.BARE_METAL
    gpu_count: int = Field(default=1, ge=1)
    work_dir: str = "~/reishi_work"
    python_bin: str = "python3"
    default_runtime_mode: Literal["host", "docker"] = "host"
    docker_image: str = ""
    docker_python_bin: str = "/opt/venv/bin/python3"
    docker_extra_args: list[str] = Field(default_factory=list)
    docker_home_mount_target: str = "/home/user"
    tt_smi_bin: str = ""
    allowed_tiers: list[RunTier] = Field(
        default_factory=lambda: [
            RunTier.T0_KERNEL_BENCH,
            RunTier.T0_PROBE,
            RunTier.OPT_LR_SWEEP,
            RunTier.T1_PROXY,
            RunTier.T2_SWEEP,
            RunTier.WEIGHT_META_TRAIN,
        ]
    )
    auto_ingest_logs: bool = True
    ssh_connect_timeout_sec: int = Field(default=10, ge=1, le=120)


class ConnectorsConfig(_StrictModel):
    ephemeral_relay: EphemeralRelayConfig = Field(default_factory=EphemeralRelayConfig)
    colab: ColabConnectorConfig = Field(default_factory=ColabConnectorConfig)
    kaggle: KaggleConnectorConfig = Field(default_factory=KaggleConnectorConfig)
    lightning: LightningConnectorConfig = Field(default_factory=LightningConnectorConfig)
    ssh_hosts: dict[str, RemoteSshHostConfig] = Field(default_factory=dict)


class ModelProviderEntry(_StrictModel):
    kind: ProviderKind
    command: str | None = None
    base_url: str | None = None
    default_model: str | None = None
    api_key_env: str | None = None
    billing_mode: Literal["subscription", "local_free", "per_token_api"] = "subscription"


class ModelProvidersConfig(BaseModel):
    """Dynamic provider definitions keyed by provider ID plus `role_routing`."""

    model_config = ConfigDict(extra="allow", frozen=True)

    role_routing: dict[str, list[str]] = Field(default_factory=dict)

    def providers(self) -> dict[str, ModelProviderEntry]:
        """Validate and return all declared named model providers."""
        extra = self.model_extra or {}
        return {
            name: ModelProviderEntry.model_validate(raw)
            for name, raw in extra.items()
        }


class NotebooksConfig(_StrictModel):
    enable_embedded_workbench: bool = True
    jupyter_gateway_url: str = "http://127.0.0.1:8888"
    jupyter_token_env: str = "REISHI_JUPYTER_TOKEN"
    allow_agent_notebook_probes: bool = True
    notebook_artifact_prefix: str = "notebooks/"


class MetadataDBConfig(_StrictModel):
    local_url: str = "sqlite:///./data/reishi_archive.db"
    orchestrator_url_env: str = "REISHI_ORCHESTRATOR_DB_URL"
    mcp_operator_url_env: str = "REISHI_MCP_OPERATOR_DB_URL"
    mcp_readonly_url_env: str = "REISHI_MCP_READONLY_DB_URL"
    human_admin_url_env: str = "REISHI_HUMAN_ADMIN_DB_URL"


class AnalyticsDBConfig(_StrictModel):
    engine: Literal["duckdb", "clickhouse"] = "duckdb"
    local_parquet_root: str = "./data/parquet"
    remote_parquet_uri: str = ""
    s3_endpoint: str = ""
    s3_region: str = "us-east-1"
    s3_access_key_env: str = "REISHI_S3_ACCESS_KEY"
    s3_secret_key_env: str = "REISHI_S3_SECRET_KEY"


class ArtifactStoreConfig(_StrictModel):
    local_root: str = "./data/artifacts"
    remote_uri: str = ""
    keep_ephemeral_checkpoints: int = Field(default=2, ge=1)
    gc_refuted_run_checkpoints_after_hours: int = Field(default=24, ge=0)
    gc_old_worktrees_after_hours: int = Field(default=12, ge=0)
    min_free_disk_gb: float = Field(default=100.0, gt=0.0)


class TelemetrySyncConfig(_StrictModel):
    spool_dir: str = "./data/spool"
    max_spool_gb: float = Field(default=20.0, gt=0.0)
    flush_interval_sec: int = Field(default=10, gt=0)
    parquet_row_group_size: int = Field(default=4096, gt=0)
    retry_backoff_max_sec: int = Field(default=60, gt=0)
    downsample_layer_metrics_on_backpressure: bool = True


class BudgetConfig(_StrictModel):
    max_daily_gpu_hours: float = Field(default=192.0, gt=0.0)
    max_weekly_gpu_hours: float = Field(default=1000.0, gt=0.0)
    max_single_run_gpu_hours: float = Field(default=48.0, gt=0.0)
    max_sweep_gpu_hours: float = Field(default=32.0, gt=0.0)
    max_parallel_arms: int = Field(default=8, ge=1)
    max_daily_api_cost_usd: float = Field(default=100.0, ge=0.0)
    warn_threshold_frac: float = Field(default=0.80, gt=0.0, le=1.0)
    require_human_approval_tiers: list[RunTier] = Field(default_factory=list)
    approval_timeout_hours: int = Field(default=48, gt=0)


class BareMetalTorchrunConfig(_StrictModel):
    hardware_sku: str = "8xH100-SXM5-80GB"
    gpu_cost_per_hour_usd: float = Field(default=2.50, ge=0.0)
    allowed_tiers: list[RunTier] = Field(default_factory=list)
    cuda_visible_devices: str = "0"
    nvml_poll_interval_sec: float = Field(default=2.0, gt=0.0)
    preflight_timeout_sec: int = Field(default=60, gt=0)
    kernel_bench_timeout_sec: int = Field(default=120, gt=0)
    precision_shadow_probe_every_n_steps: int = Field(default=250, gt=0)
    weight_spectrum_probe_every_n_steps: int = Field(default=250, gt=0)
    weight_delta_svd_rank: int = Field(default=64, gt=0)
    weight_nudge_rollback_bpb_spike: float = Field(default=0.05, gt=0.0)
    heartbeat_interval_sec: int = Field(default=15, gt=0)
    deadlock_hang_timeout_sec: int = Field(default=300, gt=0)
    steering_ipc_mode: Literal["file", "http"] = "file"
    posix_wakeup_signal: str = "SIGUSR1"
    verify_vram_reclaimed_after_kill: bool = True


class RunnerConfig(_StrictModel):
    adapter: str = "bare_metal_torchrun"
    worktree_root: str = "./data/worktrees"
    zone_c_immutable_paths: list[str] = Field(default_factory=list)
    zone_b_replay_paths: list[str] = Field(default_factory=list)
    bare_metal_torchrun: BareMetalTorchrunConfig = Field(default_factory=BareMetalTorchrunConfig)


class RSIConfig(_StrictModel):
    enable_adversarial_skeptic: bool = True
    enable_external_literature_feed: bool = True
    export_verified_rl_trajectories: bool = True
    transfer_drift_check_every_n_promotions: int = Field(default=3, ge=1)
    min_real_token_frac_synthetic_flywheel: float = Field(default=0.25, ge=0.0, le=1.0)
    enable_integrity_promotion_gate: bool = True
    enable_outcome_integrity_calibration: bool = True
    enable_surrogate_idea_ranking: bool = True
    strict_integrity_verdict_gate: bool = False
    enable_post_run_skeptic_closure: bool = True
    enable_feedback_idea_synthesis: bool = True
    enable_memory_distillation: bool = True
    enable_recursive_harness_evolution: bool = True
    enable_incident_rule_mining: bool = True
    enable_harness_rollback_watchdog: bool = True
    enable_guardrail_distillation: bool = True
    enable_prediction_calibration: bool = True
    recursion_promotion_mode: Literal["auto_quorum", "stage_only"] = "auto_quorum"
    max_harness_promotions_per_24h: int = Field(default=6, ge=1, le=50)
    max_ranker_overfit_gap: float = Field(default=0.20, ge=0.0, le=1.0)
    max_ranker_permutation_p: float = Field(default=0.15, gt=0.0, le=1.0)
    rollback_cooldown_hours: float = Field(default=6.0, ge=0.0, le=168.0)
    max_harness_total_bytes: int = Field(default=65_536, ge=4_096, le=1_048_576)
    enable_noop_short_circuit: bool = True
    auto_recursion_interval_sec: float = Field(default=300.0, ge=5.0)
    max_skeptic_backfill_per_cycle: int = Field(default=10, ge=1, le=100)
    max_feedback_ideas_per_cycle: int = Field(default=6, ge=0, le=50)


class NotificationsConfig(_StrictModel):
    """Push webhook notifications (Generic JSON, Discord, or Slack)."""

    enabled: bool = False
    webhook_url: str = ""
    webhook_url_env: str = "REISHI_WEBHOOK_URL"
    webhook_secret_env: str = "REISHI_WEBHOOK_SECRET"
    webhook_format: Literal["auto", "generic", "discord", "slack"] = "auto"
    notify_on_frontier_promotion: bool = True
    notify_on_critical_integrity: bool = True
    notify_on_approval_requested: bool = True
    notify_on_run_failure: bool = True
    notify_on_graduation_pr: bool = True
    timeout_sec: float = Field(default=8.0, gt=0.0, le=60.0)


class ScalingConfig(_StrictModel):
    bootstrap_min_historical_runs: int = Field(default=10, ge=1)
    default_prune_grace_period_pct: float = Field(default=0.15, ge=0.0, le=1.0)
    slow_warmup_axes_grace_period_pct: float = Field(default=0.25, ge=0.0, le=1.0)


class EvalConfig(_StrictModel):
    uncheatable_suite_path: str = "./data/evals/uncheatable_v1"
    monorepo_pretrain_path: str = "./data/evals/monorepo_pretrain"
    monorepo_eval_path: str = "./data/evals/monorepo_eval"
    sealed_holdout_path: str = ""


class MCPConfig(_StrictModel):
    transport: Literal["stdio", "streamable-http"] = "stdio"
    bind_host: str = "127.0.0.1"
    bind_port: int = Field(default=8765, ge=1, le=65535)
    default_context_max_tokens: int = Field(default=4000, gt=0)
    sql_query_timeout_sec: int = Field(default=10, gt=0)
    sql_max_rows: int = Field(default=500, gt=0)
    sql_max_bytes: int = Field(default=65536, gt=0)
    chart_render_dpi: int = Field(default=160, gt=0)
    max_duplicate_idea_cosine: float = Field(default=0.92, gt=0.0, le=1.0)
    record_tool_traces: bool = True
    trace_dir: str = "./data/mcp_traces"
    trace_max_response_bytes: int = Field(default=65536, gt=0)
    trace_sync_to_artifact_store: bool = True


class AutoIngestConfig(_StrictModel):
    enabled: bool = True
    watch_dirs: list[str] = Field(default_factory=list)
    include_extensions: list[str] = Field(
        default_factory=lambda: [
            ".log",
            ".txt",
            ".json",
            ".jsonl",
            ".yaml",
            ".yml",
            ".toml",
            ".csv",
            ".tsv",
        ]
    )
    default_eval_suite_id: str = "uncheatable_v1"
    default_hardware_sku: str = ""
    auto_create_incidents: bool = True
    state_file: str = "./data/auto_ingest_state.json"


class ReishiConfig(_StrictModel):
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    target_repo: TargetRepoConfig = Field(default_factory=TargetRepoConfig)
    huggingface: HuggingFaceConfig = Field(default_factory=HuggingFaceConfig)
    github: GitHubConfig = Field(default_factory=GitHubConfig)
    connectors: ConnectorsConfig = Field(default_factory=ConnectorsConfig)
    model_providers: ModelProvidersConfig = Field(default_factory=ModelProvidersConfig)
    notebooks: NotebooksConfig = Field(default_factory=NotebooksConfig)
    metadata_db: MetadataDBConfig = Field(default_factory=MetadataDBConfig)
    analytics_db: AnalyticsDBConfig = Field(default_factory=AnalyticsDBConfig)
    artifact_store: ArtifactStoreConfig = Field(default_factory=ArtifactStoreConfig)
    telemetry_sync: TelemetrySyncConfig = Field(default_factory=TelemetrySyncConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    rsi: RSIConfig = Field(default_factory=RSIConfig)
    scaling: ScalingConfig = Field(default_factory=ScalingConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)
    auto_ingest: AutoIngestConfig = Field(default_factory=AutoIngestConfig)
    notifications: NotificationsConfig = Field(default_factory=NotificationsConfig)

    def resolve_env_secret(self, env_var_name: str | None) -> str | None:
        """Read a secret strictly from `os.environ`; returns None if unset or empty."""
        if not env_var_name:
            return None
        val = os.environ.get(env_var_name, "").strip()
        return val or None

    def resolve_credential(
        self,
        env_var_name: str | None,
        *,
        base_dir: Path | None = None,
        secret_store: LocalSecretStore | None = None,
    ) -> ResolvedCredential:
        """Resolve a credential across env, local 0600 store, and OAuth/CLI providers."""
        return resolve_credential(
            env_var_name,
            base_dir=base_dir,
            secret_store=secret_store,
            allow_external_cli=self.auth.allow_cli_oauth_discovery,
        )

    def resolve_secret(
        self,
        env_var_name: str | None,
        *,
        base_dir: Path | None = None,
        secret_store: LocalSecretStore | None = None,
    ) -> str | None:
        """Resolve a secret value via env -> local 0600 store -> OAuth/CLI discovery."""
        return self.resolve_credential(
            env_var_name,
            base_dir=base_dir,
            secret_store=secret_store,
        ).value

    def inspect_secret(
        self,
        env_var_name: str | None,
        *,
        base_dir: Path | None = None,
        secret_store: LocalSecretStore | None = None,
    ) -> CredentialStatus:
        """Return non-sensitive credential status (never exposes the secret value)."""
        return self.resolve_credential(
            env_var_name,
            base_dir=base_dir,
            secret_store=secret_store,
        ).to_status()


def load_config(path: Path) -> ReishiConfig:
    """Load and strictly validate a ReiShI TOML configuration file."""
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    cfg = ReishiConfig.model_validate(raw)
    # Trigger validation of dynamic model provider blocks as well
    cfg.model_providers.providers()
    return cfg


def default_config_path(repo_root: Path | None = None) -> Path:
    """Resolve `REISHI_CONFIG` env override, else `config/reishi.toml`, else `config/reishi.example.toml`."""
    env_override = os.environ.get("REISHI_CONFIG", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    base = repo_root if repo_root is not None else Path.cwd()
    local_cfg = base / "config" / "reishi.toml"
    if local_cfg.exists():
        return local_cfg
    return base / "config" / "reishi.example.toml"
