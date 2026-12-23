"""ReiShI Layer 2 external connectors, warm-start scanners, and model provider adapters."""

from reishi.connectors.ephemeral_worker import (
    LeaseAuthError,
    WorkerLeaseClaims,
    WorkerLeaseManager,
    WorkerScope,
)
from reishi.connectors.hf_connector import (
    HFAssetKind,
    HFAssetRecord,
    HFModality,
    HuggingFaceConnector,
    HuggingFaceConnectorError,
    classify_hf_asset,
)
from reishi.connectors.model_providers import (
    AcpAgyCliProvider,
    ChatMessage,
    ModelCompletionRequest,
    ModelCompletionResponse,
    ModelProviderAdapter,
    ModelProviderRouter,
    OpenAICompatProvider,
    ProviderError,
    ProviderHealth,
    ProviderRateLimitError,
)
from reishi.connectors.recipe_scanner import (
    KernelBackend,
    RecipeScanReport,
    ScannedEvalBaseline,
    ScannedEvalRun,
    ScannedExperiment,
    ScannedKernel,
    scan_recipe_repo,
)

__all__ = [
    "AcpAgyCliProvider",
    "ChatMessage",
    "HFAssetKind",
    "HFAssetRecord",
    "HFModality",
    "HuggingFaceConnector",
    "HuggingFaceConnectorError",
    "KernelBackend",
    "LeaseAuthError",
    "ModelCompletionRequest",
    "ModelCompletionResponse",
    "ModelProviderAdapter",
    "ModelProviderRouter",
    "OpenAICompatProvider",
    "ProviderError",
    "ProviderHealth",
    "ProviderRateLimitError",
    "RecipeScanReport",
    "ScannedEvalBaseline",
    "ScannedEvalRun",
    "ScannedExperiment",
    "ScannedKernel",
    "WorkerLeaseClaims",
    "WorkerLeaseManager",
    "WorkerScope",
    "classify_hf_asset",
    "scan_recipe_repo",
]
