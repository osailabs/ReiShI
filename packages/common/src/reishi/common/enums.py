"""Canonical strongly typed enums matching ReiShI PostgreSQL and Parquet schemas 1-to-1."""

from __future__ import annotations

from enum import StrEnum


class StorageMode(StrEnum):
    LOCAL = "local"
    REMOTE = "remote"


class AcceleratorFamily(StrEnum):
    NVIDIA_GPU = "nvidia_gpu"
    GOOGLE_TPU = "google_tpu"
    TENSTORRENT = "tenstorrent"
    CPU = "cpu"


class FrameworkBackend(StrEnum):
    JAX_GPU = "jax_gpu"
    JAX_TPU = "jax_tpu"
    JAX_TT = "jax_tt"
    PYTORCH_CUDA = "pytorch_cuda"
    PYTORCH_CPU = "pytorch_cpu"


class ExperimentAxis(StrEnum):
    CORPUS = "corpus"
    KERNELS = "kernels"
    PRECISION_STABILITY = "precision_stability"
    ARCHITECTURE = "architecture"
    ATTENTION = "attention"
    OPTIMIZER_SCHEDULE = "optimizer_schedule"
    WEIGHT_SPACE = "weight_space"
    OBJECTIVE_MIDTRAIN = "objective_midtrain"
    POSTTRAIN_RLVR = "posttrain_rlvr"
    SYSTEMS_DISTRIBUTED = "systems_distributed"
    HARNESS_RSI = "harness_rsi"
    COMPOSITE = "composite"


class CodeZone(StrEnum):
    ZONE_A = "zone_a"
    ZONE_B = "zone_b"
    ZONE_C_BLOCKED = "zone_c_blocked"


class NoveltyStatus(StrEnum):
    NOVEL = "novel"
    REFINES_PRECEDENT = "refines_precedent"
    RETEST_ON_NEW_FRONTIER = "retest_on_new_frontier"
    COMPOSITION = "composition"


class Verdict(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    CONFIRMED = "confirmed"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"
    INVALID = "invalid"
    SUPERSEDED = "superseded"


class RunTier(StrEnum):
    T0_KERNEL_BENCH = "T0_kernel_bench"
    T0_PROBE = "T0_probe"
    OPT_LR_SWEEP = "opt_lr_sweep"
    T1_PROXY = "T1_proxy"
    T2_SWEEP = "T2_sweep"
    T3_VALIDATION = "T3_validation"
    CANARY = "canary"
    WSD_COOLDOWN = "wsd_cooldown"
    COMPOSITION = "composition"
    MIDTRAIN_ANNEAL = "midtrain_anneal"
    POSTTRAIN_RLVR = "posttrain_rlvr"
    WEIGHT_META_TRAIN = "weight_meta_train"
    ZONE_B_REPLAY = "zone_b_replay"


class ExecutionLane(StrEnum):
    EXPLORATORY = "exploratory"
    PROMOTION = "promotion"


class SchedulePhase(StrEnum):
    STABLE_TRUNK = "stable_trunk"
    DECAYED = "decayed"
    COSINE_MID = "cosine_mid"
    ANNEAL = "anneal"
    RLVR = "rlvr"
    MICROBENCH = "microbench"


class RunStatus(StrEnum):
    QUEUED = "queued"
    AWAITING_APPROVAL = "awaiting_approval"
    PREFLIGHT = "preflight"
    RUNNING = "running"
    PRUNED = "pruned"
    COMPLETED = "completed"
    FAILED = "failed"
    PREEMPTED = "preempted"
    CANCELLED = "cancelled"


class ExitClassification(StrEnum):
    CLEAN = "clean"
    PRUNED_BELOW_FRONTIER = "pruned_below_frontier"
    OOM = "oom"
    NAN_DIVERGENCE = "nan_divergence"
    PRECISION_COLLAPSE = "precision_collapse"
    KERNEL_NUMERICAL_MISMATCH = "kernel_numerical_mismatch"
    NCCL_DEADLOCK = "nccl_deadlock"
    HARDWARE_FAULT = "hardware_fault"
    CODE_ERROR = "code_error"
    PREFLIGHT_REJECTED = "preflight_rejected"
    PROTECTED_PATH_BLOCKED = "protected_path_blocked"
    BUDGET_EXCEEDED = "budget_exceeded"
    PREEMPTED = "preempted"
    USER_CANCELLED = "user_cancelled"


class HardwareValidityFlag(StrEnum):
    CLEAN = "clean"
    DEGRADED_THROTTLED = "degraded_throttled"
    DEGRADED_STRAGGLER = "degraded_straggler"
    DEGRADED_IO_CONTENTION = "degraded_io_contention"


class MultiplierTrend(StrEnum):
    EXPANDING = "expanding"
    CONSTANT = "constant"
    DECAYING = "decaying"
    SINGLE_POINT = "single_point"


class ConnectorKind(StrEnum):
    BARE_METAL = "bare_metal"
    COLAB_PULL = "colab_pull"
    KAGGLE_PULL = "kaggle_pull"
    TPU_VM = "tpu_vm"
    TENSTORRENT = "tenstorrent"
    SLURM = "slurm"
    RAY = "ray"
    K8S = "k8s"
    SKYPILOT = "skypilot"


class DispatchMode(StrEnum):
    PUSH = "push"
    PULL_EPHEMERAL = "pull_ephemeral"


class ProviderKind(StrEnum):
    ACP_AGY = "acp_agy"
    LOCAL_OPENAI_COMPAT = "local_openai_compat"
    DIRECT_API = "direct_api"


class InterventionKind(StrEnum):
    SURGICAL_CPT_STEERING = "surgical_cpt_steering"
    LEARNED_WEIGHT_NUDGE = "learned_weight_nudge"
    SPECTRAL_CLAMP_EDIT = "spectral_clamp_edit"
    MEMORIZATION_SUBSPACE_PRUNE = "memorization_subspace_prune"
    GROKKING_KICK = "grokking_kick"
    SWA_EMA_MERGE = "swa_ema_merge"
    MODEL_SOUP_TIES_DARE = "model_soup_ties_dare"
    WEIGHT_EXTRAPOLATION = "weight_extrapolation"
    PROGRESSIVE_GROWTH = "progressive_growth"


class OptStatePolicy(StrEnum):
    PRESERVE = "preserve"
    DAMP_MOMENTUM = "damp_momentum"
    RESET_TARGET_LAYERS = "reset_target_layers"
    PROJECT_ORTHOGONAL = "project_orthogonal"
    OFFLINE_BETWEEN_RUNS = "offline_between_runs"


class IncidentCategory(StrEnum):
    RUNTIME_CRASH = "runtime_crash"
    PERF_DEGRADATION = "perf_degradation"
    NUMERICAL_INSTABILITY = "numerical_instability"
    KERNEL_BUG = "kernel_bug"
    DATA_PIPELINE = "data_pipeline"
    DISTRIBUTED_NCCL = "distributed_nccl"
    OOM_MEMORY = "oom_memory"
    HARDWARE_DRIVER = "hardware_driver"
    EVAL_HARNESS = "eval_harness"
    TOOLING_INFRA = "tooling_infra"
    OTHER = "other"


class IncidentStatus(StrEnum):
    OPEN = "open"
    INVESTIGATING = "investigating"
    MITIGATED = "mitigated"
    RESOLVED = "resolved"
    WONTFIX = "wontfix"
    REGRESSED = "regressed"
