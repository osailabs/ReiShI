"""Background Parquet spool flusher and unified `TrainingTelemetrySession` context manager.

Composes ReiShI's Layer 1 Parquet sink/flusher with Layer 2 probes, Archive-as-Baseline
in-flight comparison, rolling loss-spike detection, and cross-OS steering IPC.
"""

from __future__ import annotations

import logging
import math
import signal
import threading
from collections import deque
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from numpy.typing import NDArray

from reishi.common.config import ReishiConfig
from reishi.common.flops import PowerLawFrontier, nll_to_bpb, nll_to_log_ppl
from reishi.common.paths import resolve_path
from reishi.sdk.grokking_radar import GrokkingRadarTracker, WeightSpectrumSnapshot
from reishi.sdk.nll_metrics import LossSpikeDetector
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
)
from reishi.sdk.resource_profiler import ResourceProfiler, ResourceProfileSample
from reishi.sdk.steering import (
    FileSteeringChannel,
    SteerAck,
    SteerActionKind,
    SteerCommand,
    register_wakeup_handler,
)
from reishi.storage.parquet_sink import (
    FlushReport,
    ParquetTelemetryWriter,
    TelemetrySpoolFlusher,
)

logger = logging.getLogger(__name__)


class AsyncTelemetryFlusher:
    """Background daemon thread running `TelemetrySpoolFlusher` with bounded exponential backoff."""

    def __init__(
        self,
        flusher: TelemetrySpoolFlusher,
        *,
        flush_interval_sec: float = 10.0,
        retry_backoff_max_sec: float = 60.0,
        pre_flush: Callable[[], None] | None = None,
    ) -> None:
        if flush_interval_sec <= 0.0:
            raise ValueError("flush_interval_sec must be positive")
        if retry_backoff_max_sec <= 0.0:
            raise ValueError("retry_backoff_max_sec must be positive")

        self._flusher = flusher
        self.flush_interval_sec = float(flush_interval_sec)
        self.retry_backoff_max_sec = float(retry_backoff_max_sec)
        self._pre_flush = pre_flush

        self._stop_event = threading.Event()
        self._flush_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_report: FlushReport | None = None
        self.consecutive_failures: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run_flush_cycle(self) -> FlushReport:
        with self._flush_lock:
            if self._pre_flush is not None:
                self._pre_flush()
            report = self._flusher.flush_once()
            self.last_report = report
            return report

    def flush_now(self) -> FlushReport:
        """Synchronously invoke the pre-flush hook (if configured) and flush finalized segments."""
        report = self._run_flush_cycle()
        if report.failed_files:
            self.consecutive_failures += 1
        else:
            self.consecutive_failures = 0
        return report

    def _loop(self) -> None:
        delay = self.flush_interval_sec
        while not self._stop_event.wait(timeout=delay):
            try:
                report = self._run_flush_cycle()
                if report.failed_files:
                    self.consecutive_failures += 1
                    delay = min(
                        self.flush_interval_sec * (2.0 ** min(self.consecutive_failures, 20)),
                        self.retry_backoff_max_sec,
                    )
                else:
                    self.consecutive_failures = 0
                    delay = self.flush_interval_sec
            except Exception:
                logger.exception("AsyncTelemetryFlusher cycle failed")
                self.consecutive_failures += 1
                delay = min(
                    self.flush_interval_sec * (2.0 ** min(self.consecutive_failures, 20)),
                    self.retry_backoff_max_sec,
                )

    def start(self) -> None:
        """Start the background daemon flusher thread (idempotent)."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="reishi-telemetry-flusher",
            daemon=True,
        )
        self._thread.start()

    def stop(
        self,
        *,
        flush_final: bool = True,
        timeout_sec: float = 30.0,
    ) -> FlushReport | None:
        """Stop the background flusher thread cleanly and optionally run a final flush."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_sec)
        self._thread = None
        if flush_final:
            return self.flush_now()
        return self.last_report


def _compute_ols_slope(points: deque[tuple[int, float]]) -> float | None:
    if len(points) < 2:
        return None
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0:
        return None
    return float(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / denom)


class TrainingTelemetrySession:
    """Zero-boilerplate context manager uniting probes, spool flushing, and steering IPC."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        run_id: str,
        node_id: str = "local",
        hardware_sku: str | None = None,
        rank: int = 0,
        gpu_index: int = 0,
        frontier: PowerLawFrontier | None = None,
        bpb_stderr: float | None = None,
        base_dir: Path | None = None,
        control_dir: Path | None = None,
        auto_flush: bool = True,
        flush_interval_sec: float | None = None,
        slope_window: int = 5,
        spike_window_size: int = 50,
        spike_z_threshold: float = 3.5,
        spike_min_warmup_steps: int = 10,
        probe_gpu: bool = True,
        register_wakeup: bool = True,
    ) -> None:
        if slope_window < 2:
            raise ValueError("slope_window must be >= 2")
        if bpb_stderr is not None and bpb_stderr < 0.0:
            raise ValueError("bpb_stderr must be non-negative")

        self.cfg = cfg
        self.run_id = run_id
        self.node_id = node_id
        self.hardware_sku = (
            hardware_sku
            if hardware_sku is not None
            else cfg.runner.bare_metal_torchrun.hardware_sku
        )
        self.rank = rank
        self.frontier = frontier
        self.bpb_stderr = bpb_stderr
        self.probe_gpu = probe_gpu

        self._writer_lock = threading.RLock()
        self._closed = False
        self._delta_history: deque[tuple[int, float]] = deque(maxlen=slope_window)

        self.writer = ParquetTelemetryWriter.from_config(cfg, base_dir=base_dir)
        self._spool_flusher = TelemetrySpoolFlusher.from_config(cfg, base_dir=base_dir)

        resolved_control_dir = (
            control_dir.expanduser().resolve()
            if control_dir is not None
            else resolve_path(cfg.telemetry_sync.spool_dir, base_dir).parent / "control"
        )
        self.steering = FileSteeringChannel(
            resolved_control_dir,
            run_id,
            signal_name=cfg.runner.bare_metal_torchrun.posix_wakeup_signal,
        )
        self._wakeup_event = threading.Event()
        self._wakeup_signal_num: int | None = None
        self._prev_wakeup_handler: Any = None
        if register_wakeup:
            sig_name = cfg.runner.bare_metal_torchrun.posix_wakeup_signal
            posix_sig = getattr(signal, sig_name, None)
            if isinstance(posix_sig, int):
                try:
                    prev_handler = signal.getsignal(posix_sig)
                except (OSError, ValueError):
                    prev_handler = None
                if register_wakeup_handler(self._wakeup_event.set, signal_name=sig_name):
                    self._wakeup_signal_num = posix_sig
                    self._prev_wakeup_handler = prev_handler

        self.grokking_radar = GrokkingRadarTracker()
        self.spike_detector = LossSpikeDetector(
            window_size=spike_window_size,
            z_threshold=spike_z_threshold,
            min_warmup_steps=spike_min_warmup_steps,
            run_id=run_id,
        )
        self.resource_profiler = ResourceProfiler(
            run_id=run_id,
            node_id=node_id,
            hardware_sku=self.hardware_sku,
            rank=rank,
            gpu_index=gpu_index,
        )

        self.flusher: AsyncTelemetryFlusher | None = None
        if auto_flush:
            eff_interval = (
                float(flush_interval_sec)
                if flush_interval_sec is not None
                else float(cfg.telemetry_sync.flush_interval_sec)
            )
            self.flusher = AsyncTelemetryFlusher(
                self._spool_flusher,
                flush_interval_sec=eff_interval,
                retry_backoff_max_sec=float(cfg.telemetry_sync.retry_backoff_max_sec),
                pre_flush=self._flush_writer_buffers,
            )
            self.flusher.start()

    def _flush_writer_buffers(self) -> None:
        with self._writer_lock:
            self.writer.flush()

    def _write_row(self, table_name: str, row: Mapping[str, Any]) -> None:
        with self._writer_lock:
            self.writer.write_row(table_name, row)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def log_step(
        self,
        step: int,
        *,
        tokens_seen: int,
        direct_flops: float,
        all_in_flops: float,
        wallclock_gpu_hours: float,
        lr: float,
        train_loss: float,
        train_bpb: float | None = None,
        val_bpb_overall: float | None = None,
        schedule_phase: str = "stable_trunk",
        is_wsd_cooldown: bool = False,
        ts: datetime | None = None,
        batch_hash: str | None = None,
        suspected_cause: str = "unknown",
        extra_fields: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Log a step metric row, compute live frontier deltas, and emit any loss anomaly."""
        if extra_fields:
            protected = sorted({"run_id", "step", "ts"} & set(extra_fields))
            if protected:
                raise ValueError(
                    f"extra_fields cannot override protected provenance key(s): {protected}"
                )

        event_ts = ts if ts is not None else datetime.now(UTC)

        frontier_ref_bpb: float | None = None
        frontier_delta_bpb: float | None = None
        frontier_delta_slope: float | None = None
        frontier_z_score: float | None = None
        live_m_flop_est: float | None = None

        if self.frontier is not None and direct_flops > 0.0:
            observed_bpb = val_bpb_overall
            if observed_bpb is not None and math.isfinite(observed_bpb):
                frontier_ref_bpb = self.frontier.predict_bpb(direct_flops)
                frontier_delta_bpb = observed_bpb - frontier_ref_bpb
                self._delta_history.append((step, frontier_delta_bpb))
                frontier_delta_slope = _compute_ols_slope(self._delta_history)
                if self.bpb_stderr is not None and self.bpb_stderr > 0.0:
                    frontier_z_score = frontier_delta_bpb / self.bpb_stderr
                if observed_bpb > self.frontier.irreducible_e:
                    live_m_flop_est = self.frontier.invert_compute(observed_bpb) / direct_flops

        row: dict[str, Any] = {
            "run_id": self.run_id,
            "step": step,
            "ts": event_ts,
            "tokens_seen": tokens_seen,
            "direct_flops": direct_flops,
            "all_in_flops": all_in_flops,
            "wallclock_gpu_hours": wallclock_gpu_hours,
            "schedule_phase": schedule_phase,
            "is_wsd_cooldown": is_wsd_cooldown,
            "train_loss": train_loss,
            "train_bpb": train_bpb,
            "val_bpb_overall": val_bpb_overall,
            "lr": lr,
            "nan_inf_count": 0 if math.isfinite(train_loss) else 1,
            "frontier_ref_bpb": frontier_ref_bpb,
            "frontier_delta_bpb": frontier_delta_bpb,
            "frontier_delta_slope": frontier_delta_slope,
            "frontier_z_score": frontier_z_score,
            "live_m_flop_est": live_m_flop_est,
        }
        if extra_fields:
            row.update(extra_fields)

        anomaly = self.spike_detector.update(
            step,
            train_loss,
            ts=event_ts,
            run_id=self.run_id,
            batch_hash=batch_hash,
            suspected_cause=suspected_cause,
        )
        if anomaly is not None:
            self._write_row("loss_anomalies", anomaly.to_telemetry_row())

        self._write_row("step_metrics", row)
        return row

    def log_weight_spectrum(
        self,
        step: int,
        layer_idx: int,
        component: str,
        weight: NDArray[Any],
        grad: NDArray[Any] | None = None,
        *,
        sam_sharpness_proxy: float | None = None,
        hessian_top_eig_proxy: float | None = None,
        adjacent_subspace_alignment: float | None = None,
        specialization_entropy: float | None = None,
        weight_delta_uri: str | None = None,
    ) -> WeightSpectrumSnapshot:
        """Compute and record a Grokking Radar weight-spectrum telemetry row."""
        snap = self.grokking_radar.observe(
            self.run_id,
            step,
            layer_idx,
            component,
            weight,
            grad,
            sam_sharpness_proxy=sam_sharpness_proxy,
            hessian_top_eig_proxy=hessian_top_eig_proxy,
            adjacent_subspace_alignment=adjacent_subspace_alignment,
            specialization_entropy=specialization_entropy,
            weight_delta_uri=weight_delta_uri,
        )
        self._write_row("weight_spectrum_metrics", snap.to_telemetry_row())
        return snap

    def log_precision(
        self,
        step: int,
        layer_idx: int,
        tensor_role: str,
        numeric_format: NumericFormat | str,
        ref_tensor: NDArray[Any],
        quant_tensor: NDArray[Any] | None = None,
        *,
        prev_weights: NDArray[Any] | None = None,
        updated_weights_quant: NDArray[Any] | None = None,
        updated_weights_ref: NDArray[Any] | None = None,
        ref_bpb: float | None = None,
        quant_bpb: float | None = None,
        max_sqnr_db: float = DEFAULT_MAX_SQNR_DB,
    ) -> PrecisionMetricSnapshot:
        """Compute and record a numeric precision shadow-probe telemetry row."""
        snap = analyze_tensor_precision(
            self.run_id,
            step,
            layer_idx,
            tensor_role,
            numeric_format,
            ref_tensor,
            quant_tensor,
            prev_weights=prev_weights,
            updated_weights_quant=updated_weights_quant,
            updated_weights_ref=updated_weights_ref,
            ref_bpb=ref_bpb,
            quant_bpb=quant_bpb,
            max_sqnr_db=max_sqnr_db,
        )
        self._write_row("precision_metrics", snap.to_telemetry_row())
        return snap

    def log_optimizer(
        self,
        step: int,
        param_group: str,
        optimizer_name: str,
        effective_lr: float,
        weight: NDArray[Any] | None = None,
        grad: NDArray[Any] | None = None,
        update: NDArray[Any] | None = None,
        *,
        momentum: NDArray[Any] | None = None,
        second_moment: NDArray[Any] | None = None,
        microbatch_grads: NDArray[Any] | None = None,
        microbatch_tokens: int | None = None,
        realized_batch_tokens: int | None = None,
        ortho_update_matrix: NDArray[Any] | None = None,
        opt_step_ms: float | None = None,
        opt_vram_gb: float | None = None,
        opt_flops_per_step: float | None = None,
    ) -> OptimizerMetricSnapshot:
        """Compute and record an optimizer telemetry row."""
        snap = analyze_optimizer_step(
            self.run_id,
            step,
            param_group,
            optimizer_name,
            effective_lr,
            weight,
            grad,
            update,
            momentum=momentum,
            second_moment=second_moment,
            microbatch_grads=microbatch_grads,
            microbatch_tokens=microbatch_tokens,
            realized_batch_tokens=realized_batch_tokens,
            ortho_update_matrix=ortho_update_matrix,
            opt_step_ms=opt_step_ms,
            opt_vram_gb=opt_vram_gb,
            opt_flops_per_step=opt_flops_per_step,
        )
        self._write_row("optimizer_metrics", snap.to_telemetry_row())
        return snap

    def log_layer(
        self,
        step: int,
        layer_idx: int,
        component: str,
        *,
        weight: NDArray[Any] | None = None,
        grad: NDArray[Any] | None = None,
        update: NDArray[Any] | None = None,
        activations: NDArray[Any] | None = None,
        residual_in: NDArray[Any] | None = None,
        branch_out: NDArray[Any] | None = None,
        prev_layer_hidden: NDArray[Any] | None = None,
        attn_probs: NDArray[Any] | None = None,
        attn_logits: NDArray[Any] | None = None,
        router_assignments: NDArray[Any] | None = None,
        prev_router_assignments: NDArray[Any] | None = None,
        loop_pass_idx: int | None = None,
        loop_prev_hidden: NDArray[Any] | None = None,
        loop_curr_hidden: NDArray[Any] | None = None,
        loop_exit_nll: float | None = None,
        adam_v: NDArray[Any] | None = None,
        prev_grad: NDArray[Any] | None = None,
        dead_unit_eps: float = 1e-8,
    ) -> LayerMetricSnapshot:
        """Compute and record a layer/component telemetry row."""
        snap = analyze_layer_step(
            self.run_id,
            step,
            layer_idx,
            component,
            weight=weight,
            grad=grad,
            update=update,
            activations=activations,
            residual_in=residual_in,
            branch_out=branch_out,
            prev_layer_hidden=prev_layer_hidden,
            attn_probs=attn_probs,
            attn_logits=attn_logits,
            router_assignments=router_assignments,
            prev_router_assignments=prev_router_assignments,
            loop_pass_idx=loop_pass_idx,
            loop_prev_hidden=loop_prev_hidden,
            loop_curr_hidden=loop_curr_hidden,
            loop_exit_nll=loop_exit_nll,
            adam_v=adam_v,
            prev_grad=prev_grad,
            dead_unit_eps=dead_unit_eps,
        )
        self._write_row("layer_metrics", snap.to_telemetry_row())
        return snap

    def log_resource(
        self,
        step: int,
        *,
        probe_gpu: bool | None = None,
        **kwargs: Any,
    ) -> ResourceProfileSample:
        """Sample host/GPU resource telemetry and write it to `resource_profiles`."""
        eff_probe = self.probe_gpu if probe_gpu is None else probe_gpu
        sample = self.resource_profiler.sample(step, probe_gpu=eff_probe, **kwargs)
        self._write_row("resource_profiles", sample.to_telemetry_row())
        return sample

    def log_eval(
        self,
        step: int,
        *,
        tokens_seen: int,
        direct_flops: float,
        all_in_flops: float,
        wallclock_gpu_hours: float,
        eval_suite_id: str,
        domain: str,
        metric_name: str,
        value: float | None = None,
        schedule_phase: str = "decayed",
        is_wsd_cooldown: bool = False,
        context_mode: str = "file",
        eval_context_len: int | None = None,
        ci_low: float | None = None,
        ci_high: float | None = None,
        n_samples: int | None = None,
        nll_sum: float | None = None,
        byte_count: int | None = None,
        token_count: int | None = None,
        ts: datetime | None = None,
    ) -> dict[str, Any]:
        """Log an evaluation. Omit value to compute BPB or log-PPL from measured totals.

        Explicitly reported values are preserved so audits can check them independently.
        """
        if value is None:
            if nll_sum is None or not math.isfinite(nll_sum):
                raise ValueError("A finite nll_sum is required to compute an evaluation")
            if metric_name == "bpb" and byte_count is not None:
                value = nll_to_bpb(nll_sum, byte_count)
            elif metric_name == "log_ppl" and token_count is not None:
                value = nll_to_log_ppl(nll_sum, token_count)
            else:
                raise ValueError("Supply value or the matching byte_count (bpb) or token_count (log_ppl)")
        row: dict[str, Any] = {
            "run_id": self.run_id,
            "step": step,
            "ts": ts if ts is not None else datetime.now(UTC),
            "tokens_seen": tokens_seen,
            "direct_flops": direct_flops,
            "all_in_flops": all_in_flops,
            "wallclock_gpu_hours": wallclock_gpu_hours,
            "schedule_phase": schedule_phase,
            "is_wsd_cooldown": is_wsd_cooldown,
            "eval_suite_id": eval_suite_id,
            "domain": domain,
            "metric_name": metric_name,
            "context_mode": context_mode,
            "eval_context_len": eval_context_len,
            "value": value,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "n_samples": n_samples,
            "nll_sum": nll_sum,
            "byte_count": byte_count,
            "token_count": token_count,
        }
        self._write_row("eval_results", row)
        return row

    @property
    def wakeup_event(self) -> threading.Event:
        """Event set whenever a POSIX wakeup signal arrives for steering."""
        return self._wakeup_event

    def poll_steering(self) -> list[SteerCommand]:
        """Atomically consume and return any pending steering commands for this run."""
        self._wakeup_event.clear()
        return self.steering.poll_commands()

    def ack_steering(
        self,
        command: SteerCommand | str,
        *,
        action: SteerActionKind | None = None,
        accepted: bool,
        step: int,
        detail: str = "",
        acked_at: datetime | None = None,
    ) -> Path:
        """Write an atomic steering acknowledgement for a processed command."""
        if isinstance(command, SteerCommand):
            cmd_id = command.command_id
            eff_action = command.action if action is None else action
        else:
            if action is None:
                raise ValueError("action is required when command is passed as a string command_id")
            cmd_id = command
            eff_action = action
        ack = SteerAck(
            command_id=cmd_id,
            run_id=self.run_id,
            action=eff_action,
            accepted=accepted,
            step=step,
            detail=detail,
            acked_at=acked_at if acked_at is not None else datetime.now(UTC),
        )
        return self.steering.write_ack(ack)

    def flush(self) -> FlushReport:
        """Flush buffered rows to spool Parquet and publish finalized segments."""
        if self.flusher is not None:
            return self.flusher.flush_now()
        self._flush_writer_buffers()
        return self._spool_flusher.flush_once()

    def close(self) -> FlushReport | None:
        """Stop background flusher after a final flush and release profiler resources."""
        if self._closed:
            return None
        self._closed = True
        try:
            if self.flusher is not None:
                return self.flusher.stop(flush_final=True)
            self._flush_writer_buffers()
            return self._spool_flusher.flush_once()
        finally:
            if self._wakeup_signal_num is not None:
                try:
                    if self._prev_wakeup_handler is not None:
                        signal.signal(self._wakeup_signal_num, self._prev_wakeup_handler)
                except (OSError, ValueError):
                    pass
                self._wakeup_signal_num = None
                self._prev_wakeup_handler = None
            self.resource_profiler.close()
