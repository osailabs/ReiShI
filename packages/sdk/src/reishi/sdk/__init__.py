"""ReiShI Layer 2 telemetry SDK: probes, steering IPC, and training session runtime."""

from reishi.sdk.framework_hooks import (
    BackendAvailability,
    JaxStepHookAdapter,
    TorchStepHookAdapter,
    detect_available_backends,
    to_numpy_array,
)
from reishi.sdk.grokking_radar import (
    GrokkingRadarTracker,
    WeightSpectrumSnapshot,
    compress_weight_delta_svd,
    compute_adjacent_subspace_alignment,
    compute_specialization_entropy,
)
from reishi.sdk.nll_metrics import (
    DEFAULT_POS_BUCKETS,
    DecomposedNLLMetrics,
    LossAnomalyEvent,
    LossSpikeDetector,
    compute_decomposed_nll,
)
from reishi.sdk.optimizer_probe import (
    LayerMetricSnapshot,
    OptimizerMetricSnapshot,
    analyze_layer_step,
    analyze_optimizer_step,
)
from reishi.sdk.precision_probe import (
    DEFAULT_MAX_SQNR_DB,
    NumericFormat,
    PrecisionMetricSnapshot,
    analyze_tensor_precision,
    outlier_kurtosis,
    quantize_dequantize,
)
from reishi.sdk.resource_profiler import (
    EnergyMetrics,
    ResourceProfiler,
    ResourceProfileSample,
    classify_hardware_validity,
    classify_roofline_regime,
    compute_energy_metrics,
)
from reishi.sdk.session import AsyncTelemetryFlusher, TrainingTelemetrySession
from reishi.sdk.steering import (
    FileSteeringChannel,
    SteerAck,
    SteerActionKind,
    SteerCommand,
    WeightNudgeGuard,
    register_wakeup_handler,
)

__all__ = [
    "DEFAULT_MAX_SQNR_DB",
    "DEFAULT_POS_BUCKETS",
    "AsyncTelemetryFlusher",
    "BackendAvailability",
    "DecomposedNLLMetrics",
    "EnergyMetrics",
    "FileSteeringChannel",
    "GrokkingRadarTracker",
    "JaxStepHookAdapter",
    "LayerMetricSnapshot",
    "LossAnomalyEvent",
    "LossSpikeDetector",
    "NumericFormat",
    "OptimizerMetricSnapshot",
    "PrecisionMetricSnapshot",
    "ResourceProfileSample",
    "ResourceProfiler",
    "SteerAck",
    "SteerActionKind",
    "SteerCommand",
    "TorchStepHookAdapter",
    "TrainingTelemetrySession",
    "WeightNudgeGuard",
    "WeightSpectrumSnapshot",
    "analyze_layer_step",
    "analyze_optimizer_step",
    "analyze_tensor_precision",
    "classify_hardware_validity",
    "classify_roofline_regime",
    "compress_weight_delta_svd",
    "compute_adjacent_subspace_alignment",
    "compute_decomposed_nll",
    "compute_energy_metrics",
    "compute_specialization_entropy",
    "detect_available_backends",
    "outlier_kurtosis",
    "quantize_dequantize",
    "register_wakeup_handler",
    "to_numpy_array",
]
