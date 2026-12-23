"""Cross-OS in-flight steering IPC channel and rollback-guarded weight-nudge controller.

Implements the steering and safe weight-space nudging protocol from
`docs/RUNNER_SPEC.md` (Section 2) without unconditionally referencing POSIX-only signals.
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
import signal
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.paths import atomic_write_text
from reishi.storage.artifacts import ArtifactRecord, ArtifactStore, RetentionPolicy


class SteerActionKind(StrEnum):
    """Supported in-flight steering actions."""

    PRUNE = "prune"
    EXTEND_TOKENS = "extend_tokens"
    FORK_WSD_COOLDOWN = "fork_wsd_cooldown"
    APPLY_WEIGHT_NUDGE = "apply_weight_nudge"


class SteerCommand(BaseModel):
    """Typed steering command sent from orchestrator to a running worker."""

    model_config = ConfigDict(extra="forbid")

    command_id: str
    run_id: str
    action: SteerActionKind
    payload: dict[str, Any] = Field(default_factory=dict)
    issued_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SteerAck(BaseModel):
    """Typed acknowledgement written by a worker after processing a `SteerCommand`."""

    model_config = ConfigDict(extra="forbid")

    command_id: str
    run_id: str
    action: SteerActionKind
    accepted: bool
    step: int
    detail: str = ""
    acked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _validate_safe_segment(value: str, label: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if value in {".", ".."} or any(sep in value for sep in ("/", "\\", "\x00")):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return value


def register_wakeup_handler(
    callback: Callable[[], None] | None = None,
    *,
    signal_name: str = "SIGUSR1",
) -> bool:
    """Safely register an optional POSIX wakeup signal handler (no-op on Windows).

    Returns `True` if a handler was installed, or `False` when the signal is unavailable
    on the current OS or cannot be installed (e.g., outside the main thread).
    """
    posix_sig = getattr(signal, signal_name, None)
    if posix_sig is None:
        return False

    def _handler(_signum: int, _frame: object) -> None:
        if callback is not None:
            callback()

    try:
        signal.signal(posix_sig, _handler)
    except (OSError, ValueError):
        return False
    return True


class FileSteeringChannel:
    """Cross-OS atomic file IPC channel for orchestrator-to-worker in-flight steering.

    Layout:
        `<control_dir>/<run_id>/commands/<seq:012d>_<command_id>.json`
        `<control_dir>/<run_id>/consumed/<seq:012d>_<command_id>.json`
        `<control_dir>/<run_id>/acks/<command_id>.json`
    """

    def __init__(
        self,
        control_dir: Path,
        run_id: str,
        *,
        signal_name: str = "SIGUSR1",
    ) -> None:
        self.run_id = _validate_safe_segment(run_id, "run_id")
        self.control_dir = control_dir.expanduser().resolve()
        self.run_dir = self.control_dir / self.run_id
        self.commands_dir = self.run_dir / "commands"
        self.consumed_dir = self.run_dir / "consumed"
        self.acks_dir = self.run_dir / "acks"
        self.signal_name = signal_name

    def _next_sequence_number(self) -> int:
        max_seq = 0
        for directory in (self.commands_dir, self.consumed_dir):
            if not directory.exists():
                continue
            for entry in directory.iterdir():
                if not entry.is_file() or not entry.name.endswith(".json") or entry.name.startswith("."):
                    continue
                prefix = entry.name.split("_", 1)[0]
                if prefix.isdigit():
                    max_seq = max(max_seq, int(prefix))
        return max_seq + 1

    def send_command(
        self,
        cmd: SteerCommand,
        *,
        target_pid: int | None = None,
    ) -> Path:
        """Atomically enqueue a steering command and optionally notify `target_pid`."""
        if cmd.run_id != self.run_id:
            raise ValueError(
                f"Command run_id '{cmd.run_id}' does not match channel run_id '{self.run_id}'"
            )
        cmd_id = _validate_safe_segment(cmd.command_id, "command_id")
        seq = self._next_sequence_number()
        dest = self.commands_dir / f"{seq:012d}_{cmd_id}.json"
        atomic_write_text(dest, cmd.model_dump_json(indent=2))

        if target_pid is not None:
            posix_sig = getattr(signal, self.signal_name, None)
            if posix_sig is not None:
                with contextlib.suppress(OSError):
                    os.kill(target_pid, posix_sig)
        return dest

    def poll_commands(self) -> list[SteerCommand]:
        """Atomically claim and return pending commands in FIFO order (at-most-once)."""
        if not self.commands_dir.exists():
            return []

        self.consumed_dir.mkdir(parents=True, exist_ok=True)
        pending_files = sorted(
            p
            for p in self.commands_dir.iterdir()
            if p.is_file()
            and p.name.endswith(".json")
            and not p.name.startswith(".")
            and not p.name.endswith(".tmp")
        )

        claimed: list[SteerCommand] = []
        for src in pending_files:
            consumed_path = self.consumed_dir / src.name
            try:
                os.replace(src, consumed_path)
            except FileNotFoundError:
                # Another concurrent poller already claimed this command.
                continue
            raw = consumed_path.read_text(encoding="utf-8")
            claimed.append(SteerCommand.model_validate_json(raw))
        return claimed

    def write_ack(self, ack: SteerAck) -> Path:
        """Atomically persist a worker acknowledgement for a processed command."""
        if ack.run_id != self.run_id:
            raise ValueError(
                f"Ack run_id '{ack.run_id}' does not match channel run_id '{self.run_id}'"
            )
        cmd_id = _validate_safe_segment(ack.command_id, "command_id")
        dest = self.acks_dir / f"{cmd_id}.json"
        atomic_write_text(dest, ack.model_dump_json(indent=2))
        return dest

    def read_acks(self) -> list[SteerAck]:
        """Read all persisted acknowledgements for this run ordered by timestamp."""
        if not self.acks_dir.exists():
            return []

        acks: list[SteerAck] = []
        for path in sorted(self.acks_dir.iterdir()):
            if (
                not path.is_file()
                or not path.name.endswith(".json")
                or path.name.startswith(".")
                or path.name.endswith(".tmp")
            ):
                continue
            raw = path.read_text(encoding="utf-8")
            acks.append(SteerAck.model_validate_json(raw))
        acks.sort(key=lambda a: (a.acked_at, a.command_id))
        return acks


class WeightNudgeGuard:
    """Three-step rollback-guarded weight-space nudge safety protocol.

    1. `snapshot_pre_nudge(...)` stores an atomic pre-nudge shadow checkpoint.
    2. `evaluate_post_0step(...)` restores verified bytes if post-nudge BPB spikes above threshold.
    3. `evaluate_washout_survival(...)` verifies validation gain survived K optimizer steps.
    """

    def __init__(
        self,
        artifact_store: ArtifactStore,
        rollback_bpb_spike: float = 0.05,
    ) -> None:
        if not math.isfinite(rollback_bpb_spike) or rollback_bpb_spike <= 0.0:
            raise ValueError("rollback_bpb_spike must be a finite positive number")
        self.artifact_store = artifact_store
        self.rollback_bpb_spike = float(rollback_bpb_spike)

    def snapshot_pre_nudge(
        self,
        run_id: str,
        step: int,
        weights_bytes: bytes,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRecord:
        """Persist an atomic, SHA-256-verified pre-nudge shadow checkpoint."""
        safe_run_id = _validate_safe_segment(run_id, "run_id")
        if step < 0:
            raise ValueError("step must be non-negative")
        key = f"runs/{safe_run_id}/pre_nudge/step_{step:09d}_{secrets.token_hex(4)}.bin"
        return self.artifact_store.put_bytes(
            key,
            weights_bytes,
            retention_policy=RetentionPolicy.EPHEMERAL,
            run_id=safe_run_id,
            step=step,
            kind="pre_nudge_checkpoint",
            metadata=metadata,
        )

    def evaluate_post_0step(
        self,
        pre_val_bpb: float,
        post_0step_val_bpb: float,
        *,
        rollback_key: str,
    ) -> tuple[bool, bytes | None]:
        """Auto-rollback to `rollback_key` if BPB spikes past `rollback_bpb_spike` (or NaN/Inf)."""
        if not math.isfinite(pre_val_bpb):
            raise ValueError("pre_val_bpb must be finite")
        should_rollback = (
            not math.isfinite(post_0step_val_bpb)
            or (post_0step_val_bpb - pre_val_bpb) > self.rollback_bpb_spike
        )
        if should_rollback:
            restored = self.artifact_store.get_bytes(rollback_key)
            return True, restored
        return False, None

    def evaluate_washout_survival(
        self,
        pre_val_bpb: float,
        post_0step_val_bpb: float,
        post_kstep_val_bpb: float,
        *,
        min_retained_frac: float = 0.25,
    ) -> bool:
        """Return `True` iff a step-0 BPB improvement retained meaningful gain after K steps."""
        if not (0.0 < min_retained_frac <= 1.0):
            raise ValueError("min_retained_frac must lie in (0, 1]")
        if not (
            math.isfinite(pre_val_bpb)
            and math.isfinite(post_0step_val_bpb)
            and math.isfinite(post_kstep_val_bpb)
        ):
            return False
        initial_gain = pre_val_bpb - post_0step_val_bpb
        if initial_gain <= 0.0:
            return False
        retained_gain = pre_val_bpb - post_kstep_val_bpb
        return retained_gain > 0.0 and (retained_gain / initial_gain) >= min_retained_frac
