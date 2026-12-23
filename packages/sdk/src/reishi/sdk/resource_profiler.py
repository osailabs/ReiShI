"""Cross-OS system and GPU resource profiler using psutil and lazy pynvml.

Implements `resource_profiles` from `schemas/analytics/001_telemetry_tables.sql`
and `docs/RUNNER_SPEC.md` (Section 2).
"""

from __future__ import annotations

import contextlib
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Self

import psutil
from pydantic import BaseModel, ConfigDict

from reishi.common.enums import HardwareValidityFlag

_BYTES_PER_GIB = float(1024**3)
_BYTES_PER_MB = 1_000_000.0


@dataclass(frozen=True)
class EnergyMetrics:
    """Power and energy efficiency ratios for a training step."""

    tflops_per_watt: float | None
    tok_per_sec_per_watt: float | None
    joules_per_token: float | None


@dataclass(frozen=True)
class _GpuTelemetry:
    gpu_sm_util_pct: float | None = None
    hbm_alloc_gb: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    clock_throttled: bool = False
    ecc_xid_count: int = 0


class ResourceProfileSample(BaseModel):
    """Telemetry row matching `resource_profiles` columns 1-to-1."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step: int
    ts: datetime
    node_id: str
    hardware_sku: str
    rank: int
    gpu_sm_util_pct: float | None = None
    tensor_core_util_pct: float | None = None
    accel_matrix_util_pct: float | None = None
    mfu: float | None = None
    compile_graph_breaks: int = 0
    hbm_alloc_gb: float | None = None
    hbm_reserved_gb: float | None = None
    hbm_frag_ratio: float | None = None
    hbm_bw_util_pct: float | None = None
    hbm_read_gbps: float | None = None
    hbm_write_gbps: float | None = None
    l2_hit_rate_pct: float | None = None
    pcie_h2d_gbps: float | None = None
    pcie_d2h_gbps: float | None = None
    roofline_regime: str | None = None
    step_time_ms: float | None = None
    fwd_ms: float | None = None
    bwd_ms: float | None = None
    opt_ms: float | None = None
    comm_wait_ms: float | None = None
    dataloader_stall_ms: float | None = None
    checkpoint_pause_ms: float | None = None
    nvlink_gbps: float | None = None
    ib_gbps: float | None = None
    accel_fabric_gbps: float | None = None
    comm_algbw_gbps: float | None = None
    comm_busbw_gbps: float | None = None
    comm_op_breakdown_json: dict[str, Any] | None = None
    comm_hidden_overlap_frac: float | None = None
    straggler_skew_ms: float | None = None
    nvme_read_mbps: float | None = None
    nvme_write_mbps: float | None = None
    page_cache_hit_pct: float | None = None
    dataloader_tok_per_s_per_core: float | None = None
    pipeline_stage_ms_json: dict[str, Any] | None = None
    wan_tailscale_mbps: float | None = None
    wan_rtt_ms: float | None = None
    cpu_util_pct: float | None = None
    host_ram_gb: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    tflops_per_watt: float | None = None
    tok_per_sec_per_watt: float | None = None
    clock_throttled: bool = False
    ecc_xid_count: int = 0
    hardware_validity_flag: HardwareValidityFlag = HardwareValidityFlag.CLEAN

    def to_telemetry_row(self) -> dict[str, Any]:
        """Serialize to a Parquet/DuckDB-ready dict matching `resource_profiles`."""
        row = self.model_dump()
        row["hardware_validity_flag"] = str(self.hardware_validity_flag)
        if row["comm_op_breakdown_json"] is not None:
            row["comm_op_breakdown_json"] = json.dumps(row["comm_op_breakdown_json"])
        if row["pipeline_stage_ms_json"] is not None:
            row["pipeline_stage_ms_json"] = json.dumps(row["pipeline_stage_ms_json"])
        return row


def compute_energy_metrics(
    *,
    gpu_power_w: float | None,
    achieved_tflops: float | None = None,
    tokens_per_sec: float | None = None,
) -> EnergyMetrics:
    """Compute TFLOPs/W, tok/s/W, and Joules/token from real measured power and throughput."""
    if gpu_power_w is None or gpu_power_w <= 0.0:
        return EnergyMetrics(
            tflops_per_watt=None,
            tok_per_sec_per_watt=None,
            joules_per_token=None,
        )

    tflops_per_watt = (
        float(achieved_tflops / gpu_power_w) if achieved_tflops is not None else None
    )
    tok_per_sec_per_watt = (
        float(tokens_per_sec / gpu_power_w) if tokens_per_sec is not None else None
    )
    joules_per_token = (
        float(gpu_power_w / tokens_per_sec)
        if tokens_per_sec is not None and tokens_per_sec > 0.0
        else None
    )
    return EnergyMetrics(
        tflops_per_watt=tflops_per_watt,
        tok_per_sec_per_watt=tok_per_sec_per_watt,
        joules_per_token=joules_per_token,
    )


def classify_hardware_validity(
    *,
    clock_throttled: bool,
    step_time_ms: float | None = None,
    straggler_skew_ms: float | None = None,
    dataloader_stall_ms: float | None = None,
) -> HardwareValidityFlag:
    """Classify step hardware cleanliness for Archive-as-Baseline validity gating."""
    if clock_throttled:
        return HardwareValidityFlag.DEGRADED_THROTTLED
    if step_time_ms is not None and step_time_ms > 0.0:
        if straggler_skew_ms is not None and (straggler_skew_ms / step_time_ms) > 0.15:
            return HardwareValidityFlag.DEGRADED_STRAGGLER
        if dataloader_stall_ms is not None and (dataloader_stall_ms / step_time_ms) > 0.25:
            return HardwareValidityFlag.DEGRADED_IO_CONTENTION
    return HardwareValidityFlag.CLEAN


def classify_roofline_regime(
    *,
    step_time_ms: float | None = None,
    fwd_ms: float | None = None,
    bwd_ms: float | None = None,
    comm_wait_ms: float | None = None,
    dataloader_stall_ms: float | None = None,
    gpu_sm_util_pct: float | None = None,
    hbm_bw_util_pct: float | None = None,
    mfu: float | None = None,
) -> str | None:
    """Classify dominant step bottleneck into `'compute' | 'memory' | 'comm' | 'io'`."""
    if step_time_ms is not None and step_time_ms > 0.0:
        io_frac = (dataloader_stall_ms / step_time_ms) if dataloader_stall_ms is not None else 0.0
        comm_frac = (comm_wait_ms / step_time_ms) if comm_wait_ms is not None else 0.0
        if io_frac > 0.25 and io_frac >= comm_frac:
            return "io"
        if comm_frac > 0.25:
            return "comm"

    if hbm_bw_util_pct is not None and gpu_sm_util_pct is not None:
        if hbm_bw_util_pct > gpu_sm_util_pct and hbm_bw_util_pct >= 50.0:
            return "memory"
        if gpu_sm_util_pct >= 50.0:
            return "compute"

    if mfu is not None:
        return "compute" if mfu >= 0.35 else "memory"

    if step_time_ms is not None and step_time_ms > 0.0 and (fwd_ms is not None or bwd_ms is not None):
        compute_frac = ((fwd_ms or 0.0) + (bwd_ms or 0.0)) / step_time_ms
        return "compute" if compute_frac >= 0.5 else "memory"

    return None


class _NvmlSession:
    """Lazy, reusable NVML device handle with clean shutdown."""

    def __init__(self, gpu_index: int) -> None:
        self.gpu_index = gpu_index
        self._pynvml: Any | None = None
        self._handle: Any | None = None
        self._unavailable = False

    def _ensure_initialized(self) -> tuple[Any, Any] | None:
        if self._unavailable:
            return None
        if self._pynvml is not None and self._handle is not None:
            return self._pynvml, self._handle
        try:
            import pynvml
        except ImportError:
            self._unavailable = True
            return None

        initialized = False
        try:
            pynvml.nvmlInit()
            initialized = True
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:
            if initialized:
                with contextlib.suppress(Exception):
                    pynvml.nvmlShutdown()
            self._unavailable = True
            return None

        self._pynvml = pynvml
        self._handle = handle
        return pynvml, handle

    def sample(self) -> _GpuTelemetry | None:
        ctx = self._ensure_initialized()
        if ctx is None:
            return None
        pynvml, handle = ctx
        try:
            sm_util: float | None = None
            with contextlib.suppress(pynvml.NVMLError):
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                sm_util = float(util.gpu)

            hbm_alloc_gb: float | None = None
            with contextlib.suppress(pynvml.NVMLError):
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                hbm_alloc_gb = float(mem.used) / _BYTES_PER_GIB

            temp_c: float | None = None
            with contextlib.suppress(pynvml.NVMLError):
                temp_c = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )

            power_w: float | None = None
            with contextlib.suppress(pynvml.NVMLError):
                power_w = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0

            clock_throttled = False
            with contextlib.suppress(pynvml.NVMLError):
                reasons = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
                benign_mask = int(
                    getattr(pynvml, "nvmlClocksThrottleReasonGpuIdle", 0)
                ) | int(
                    getattr(pynvml, "nvmlClocksThrottleReasonApplicationsClocksSetting", 0)
                )
                clock_throttled = (reasons & ~benign_mask) != 0

            ecc_count = 0
            with contextlib.suppress(pynvml.NVMLError, AttributeError):
                ecc_count = int(
                    pynvml.nvmlDeviceGetTotalEccErrors(
                        handle,
                        pynvml.NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                        pynvml.NVML_VOLATILE_ECC,
                    )
                )

            return _GpuTelemetry(
                gpu_sm_util_pct=sm_util,
                hbm_alloc_gb=hbm_alloc_gb,
                gpu_temp_c=temp_c,
                gpu_power_w=power_w,
                clock_throttled=clock_throttled,
                ecc_xid_count=ecc_count,
            )
        except Exception:
            return None

    def close(self) -> None:
        pynvml = self._pynvml
        self._pynvml = None
        self._handle = None
        if pynvml is not None:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()


def _read_disk_bytes() -> tuple[int, int] | None:
    try:
        io = psutil.disk_io_counters()
        if io is None:
            return None
        return int(io.read_bytes), int(io.write_bytes)
    except (OSError, AttributeError):
        return None


def _read_net_bytes() -> int | None:
    try:
        net = psutil.net_io_counters()
        if net is None:
            return None
        return int(net.bytes_sent) + int(net.bytes_recv)
    except (OSError, AttributeError):
        return None


class ResourceProfiler:
    """Cross-OS live resource profiler producing `ResourceProfileSample` rows."""

    def __init__(
        self,
        run_id: str,
        node_id: str,
        hardware_sku: str,
        rank: int = 0,
        gpu_index: int = 0,
    ) -> None:
        self.run_id = run_id
        self.node_id = node_id
        self.hardware_sku = hardware_sku
        self.rank = rank
        self.gpu_index = gpu_index

        # Prime psutil CPU% delta measurement without blocking.
        psutil.cpu_percent(interval=None)
        self._last_ts: float = time.monotonic()
        self._last_disk: tuple[int, int] | None = _read_disk_bytes()
        self._last_net: int | None = _read_net_bytes()
        self._nvml = _NvmlSession(gpu_index)
        self.last_energy: EnergyMetrics | None = None

    def close(self) -> None:
        """Release the cached NVML session if initialized."""
        self._nvml.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def sample(
        self,
        step: int,
        *,
        ts: datetime | None = None,
        step_time_ms: float | None = None,
        fwd_ms: float | None = None,
        bwd_ms: float | None = None,
        opt_ms: float | None = None,
        comm_wait_ms: float | None = None,
        dataloader_stall_ms: float | None = None,
        checkpoint_pause_ms: float | None = None,
        straggler_skew_ms: float | None = None,
        tokens_per_sec: float | None = None,
        achieved_tflops: float | None = None,
        mfu: float | None = None,
        gpu_sm_util_pct: float | None = None,
        tensor_core_util_pct: float | None = None,
        accel_matrix_util_pct: float | None = None,
        compile_graph_breaks: int = 0,
        hbm_alloc_gb: float | None = None,
        hbm_reserved_gb: float | None = None,
        hbm_bw_util_pct: float | None = None,
        hbm_read_gbps: float | None = None,
        hbm_write_gbps: float | None = None,
        l2_hit_rate_pct: float | None = None,
        pcie_h2d_gbps: float | None = None,
        pcie_d2h_gbps: float | None = None,
        nvlink_gbps: float | None = None,
        ib_gbps: float | None = None,
        accel_fabric_gbps: float | None = None,
        comm_algbw_gbps: float | None = None,
        comm_busbw_gbps: float | None = None,
        comm_op_breakdown_json: dict[str, Any] | None = None,
        comm_hidden_overlap_frac: float | None = None,
        page_cache_hit_pct: float | None = None,
        dataloader_tok_per_s_per_core: float | None = None,
        pipeline_stage_ms_json: dict[str, Any] | None = None,
        wan_rtt_ms: float | None = None,
        gpu_temp_c: float | None = None,
        gpu_power_w: float | None = None,
        clock_throttled: bool | None = None,
        ecc_xid_count: int | None = None,
        probe_gpu: bool = True,
    ) -> ResourceProfileSample:
        """Collect host (psutil) and optional NVIDIA GPU (lazy pynvml) telemetry for `step`."""
        now_mono = time.monotonic()
        dt = now_mono - self._last_ts
        self._last_ts = now_mono

        cpu_util_pct = float(psutil.cpu_percent(interval=None))
        host_ram_gb = float(psutil.virtual_memory().used) / _BYTES_PER_GIB

        curr_disk = _read_disk_bytes()
        nvme_read_mbps: float | None = None
        nvme_write_mbps: float | None = None
        if curr_disk is not None and self._last_disk is not None and dt > 0.0:
            dr = max(0, curr_disk[0] - self._last_disk[0])
            dw = max(0, curr_disk[1] - self._last_disk[1])
            nvme_read_mbps = (dr / _BYTES_PER_MB) / dt
            nvme_write_mbps = (dw / _BYTES_PER_MB) / dt
        self._last_disk = curr_disk

        curr_net = _read_net_bytes()
        wan_tailscale_mbps: float | None = None
        if curr_net is not None and self._last_net is not None and dt > 0.0:
            dn = max(0, curr_net - self._last_net)
            wan_tailscale_mbps = (dn / _BYTES_PER_MB) / dt
        self._last_net = curr_net

        gpu = self._nvml.sample() if probe_gpu else None

        eff_sm_util = gpu_sm_util_pct if gpu_sm_util_pct is not None else (
            gpu.gpu_sm_util_pct if gpu is not None else None
        )
        eff_hbm_alloc = hbm_alloc_gb if hbm_alloc_gb is not None else (
            gpu.hbm_alloc_gb if gpu is not None else None
        )
        # Do not fall back to total physical VRAM capacity for allocator-reserved HBM.
        eff_hbm_reserved = hbm_reserved_gb
        eff_temp = gpu_temp_c if gpu_temp_c is not None else (
            gpu.gpu_temp_c if gpu is not None else None
        )
        eff_power = gpu_power_w if gpu_power_w is not None else (
            gpu.gpu_power_w if gpu is not None else None
        )
        eff_throttled = clock_throttled if clock_throttled is not None else (
            gpu.clock_throttled if gpu is not None else False
        )
        eff_ecc = ecc_xid_count if ecc_xid_count is not None else (
            gpu.ecc_xid_count if gpu is not None else 0
        )

        hbm_frag_ratio: float | None = None
        if (
            hbm_alloc_gb is not None
            and hbm_reserved_gb is not None
            and hbm_reserved_gb > 0.0
        ):
            hbm_frag_ratio = float(hbm_alloc_gb / hbm_reserved_gb)

        roofline_regime = classify_roofline_regime(
            step_time_ms=step_time_ms,
            fwd_ms=fwd_ms,
            bwd_ms=bwd_ms,
            comm_wait_ms=comm_wait_ms,
            dataloader_stall_ms=dataloader_stall_ms,
            gpu_sm_util_pct=eff_sm_util,
            hbm_bw_util_pct=hbm_bw_util_pct,
            mfu=mfu,
        )

        energy = compute_energy_metrics(
            gpu_power_w=eff_power,
            achieved_tflops=achieved_tflops,
            tokens_per_sec=tokens_per_sec,
        )
        self.last_energy = energy

        validity = classify_hardware_validity(
            clock_throttled=eff_throttled,
            step_time_ms=step_time_ms,
            straggler_skew_ms=straggler_skew_ms,
            dataloader_stall_ms=dataloader_stall_ms,
        )

        return ResourceProfileSample(
            run_id=self.run_id,
            step=step,
            ts=ts if ts is not None else datetime.now(UTC),
            node_id=self.node_id,
            hardware_sku=self.hardware_sku,
            rank=self.rank,
            gpu_sm_util_pct=eff_sm_util,
            tensor_core_util_pct=tensor_core_util_pct,
            accel_matrix_util_pct=accel_matrix_util_pct,
            mfu=mfu,
            compile_graph_breaks=compile_graph_breaks,
            hbm_alloc_gb=eff_hbm_alloc,
            hbm_reserved_gb=eff_hbm_reserved,
            hbm_frag_ratio=hbm_frag_ratio,
            hbm_bw_util_pct=hbm_bw_util_pct,
            hbm_read_gbps=hbm_read_gbps,
            hbm_write_gbps=hbm_write_gbps,
            l2_hit_rate_pct=l2_hit_rate_pct,
            pcie_h2d_gbps=pcie_h2d_gbps,
            pcie_d2h_gbps=pcie_d2h_gbps,
            roofline_regime=roofline_regime,
            step_time_ms=step_time_ms,
            fwd_ms=fwd_ms,
            bwd_ms=bwd_ms,
            opt_ms=opt_ms,
            comm_wait_ms=comm_wait_ms,
            dataloader_stall_ms=dataloader_stall_ms,
            checkpoint_pause_ms=checkpoint_pause_ms,
            nvlink_gbps=nvlink_gbps,
            ib_gbps=ib_gbps,
            accel_fabric_gbps=accel_fabric_gbps,
            comm_algbw_gbps=comm_algbw_gbps,
            comm_busbw_gbps=comm_busbw_gbps,
            comm_op_breakdown_json=comm_op_breakdown_json,
            comm_hidden_overlap_frac=comm_hidden_overlap_frac,
            straggler_skew_ms=straggler_skew_ms,
            nvme_read_mbps=nvme_read_mbps,
            nvme_write_mbps=nvme_write_mbps,
            page_cache_hit_pct=page_cache_hit_pct,
            dataloader_tok_per_s_per_core=dataloader_tok_per_s_per_core,
            pipeline_stage_ms_json=pipeline_stage_ms_json,
            wan_tailscale_mbps=wan_tailscale_mbps,
            wan_rtt_ms=wan_rtt_ms,
            cpu_util_pct=cpu_util_pct,
            host_ram_gb=host_ram_gb,
            gpu_temp_c=eff_temp,
            gpu_power_w=eff_power,
            tflops_per_watt=energy.tflops_per_watt,
            tok_per_sec_per_watt=energy.tok_per_sec_per_watt,
            clock_throttled=eff_throttled,
            ecc_xid_count=eff_ecc,
            hardware_validity_flag=validity,
        )
