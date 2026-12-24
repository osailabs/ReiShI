"""ReiShI cross-OS CLI package."""

from reishi.cli.auth_cmd import auth_app
from reishi.cli.ingest import IngestReport, run_warm_start_ingest
from reishi.cli.main import (
    app,
    parse_search_dimension,
    parse_sweep_observation,
    sweep_app,
)
from reishi.cli.setup_mcp import (
    McpClientTarget,
    SetupMcpResult,
    build_mcp_server_spec,
    default_client_config_path,
    detect_reishi_executable,
    setup_mcp_client,
)
from reishi.cli.wrap import (
    WrapRunOptions,
    WrapRunReport,
    detect_runtime_environment,
    run_wrapped_command,
)

__all__ = [
    "IngestReport",
    "McpClientTarget",
    "SetupMcpResult",
    "WrapRunOptions",
    "WrapRunReport",
    "app",
    "auth_app",
    "build_mcp_server_spec",
    "default_client_config_path",
    "detect_reishi_executable",
    "detect_runtime_environment",
    "parse_search_dimension",
    "parse_sweep_observation",
    "run_warm_start_ingest",
    "run_wrapped_command",
    "setup_mcp_client",
    "sweep_app",
]
