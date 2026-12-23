"""Heterogeneous GPU pool router and shared calibration canary manager."""

from __future__ import annotations

from datetime import UTC, datetime

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict

from reishi.common.config import ReishiConfig
from reishi.common.enums import ConnectorKind, DispatchMode, RunTier
from reishi.storage.database import DatabaseManager
from reishi.storage.models import ClusterNode, EnvFingerprint

_EXPLORATORY_TIERS: frozenset[str] = frozenset(
    {
        RunTier.T0_KERNEL_BENCH.value,
        RunTier.T0_PROBE.value,
        RunTier.OPT_LR_SWEEP.value,
        RunTier.T1_PROXY.value,
        RunTier.WEIGHT_META_TRAIN.value,
    }
)
_EPHEMERAL_CONNECTORS: frozenset[str] = frozenset(
    {
        ConnectorKind.COLAB_PULL.value,
        ConnectorKind.KAGGLE_PULL.value,
    }
)


class _StrictFrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RoutingDecision(_StrictFrozenModel):
    """Result of routing a run tier across registered heterogeneous `ClusterNode` rows."""

    assigned: bool
    node_id: str | None
    connector_kind: str | None
    hardware_sku: str | None
    estimated_cost_usd: float | None
    reason: str
    rejected_nodes: dict[str, str]


class CalibrationCanaryDecision(_StrictFrozenModel):
    """Decision on whether a shared calibration canary must run before trusting scores."""

    canary_required: bool
    fingerprint_hash: str
    existing_calibrated_hash: str | None
    reason: str


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class HeterogeneousPoolRouter:
    """Routes exploratory runs to cheap/ephemeral nodes and heavy runs to persistent flagships."""

    def __init__(self, cfg: ReishiConfig, db: DatabaseManager) -> None:
        self._cfg = cfg
        self._db = db

    def select_node(
        self,
        tier: RunTier,
        *,
        requested_gpus: int = 1,
        estimated_gpu_hours: float = 1.0,
        preferred_hardware_sku: str | None = None,
        sku_hourly_rates: dict[str, float] | None = None,
        now: datetime | None = None,
    ) -> RoutingDecision:
        """Select the optimal eligible `ClusterNode` for `tier`, recording rejection reasons."""
        if requested_gpus < 1:
            raise ValueError(f"requested_gpus must be >= 1, got {requested_gpus}")
        if estimated_gpu_hours < 0.0:
            raise ValueError(f"estimated_gpu_hours must be >= 0, got {estimated_gpu_hours}")

        ref_now = _as_utc(now if now is not None else datetime.now(UTC))
        min_free_disk = self._cfg.artifact_store.min_free_disk_gb
        handoff_margin_sec = self._cfg.connectors.ephemeral_relay.preempt_handoff_margin_sec
        default_kaggle_quota = self._cfg.connectors.kaggle.default_weekly_gpu_quota_hours
        tier_str = tier.value

        with self._db.session() as session:
            nodes = list(session.execute(sa.select(ClusterNode)).scalars())

        if not nodes:
            return RoutingDecision(
                assigned=False,
                node_id=None,
                connector_kind=None,
                hardware_sku=None,
                estimated_cost_usd=None,
                reason="No cluster nodes registered.",
                rejected_nodes={},
            )

        rejected: dict[str, str] = {}
        eligible: list[tuple[ClusterNode, float | None]] = []

        for node in nodes:
            if node.health_status != "healthy":
                rejected[node.node_id] = f"unhealthy status '{node.health_status}'"
                continue
            if node.free_gpus < requested_gpus:
                rejected[node.node_id] = (
                    f"insufficient free GPUs ({node.free_gpus} < {requested_gpus})"
                )
                continue
            if node.free_disk_gb is not None and node.free_disk_gb < min_free_disk:
                rejected[node.node_id] = (
                    f"insufficient free disk ({node.free_disk_gb:.1f} GB < {min_free_disk:.1f} GB)"
                )
                continue
            allowed = node.allowed_tiers or []
            if tier_str not in allowed:
                rejected[node.node_id] = f"tier '{tier_str}' not allowed on node"
                continue
            if node.session_expires_at is not None and (
                node.connector_kind in _EPHEMERAL_CONNECTORS
                or node.dispatch_mode == DispatchMode.PULL_EPHEMERAL.value
            ):
                remaining_sec = (_as_utc(node.session_expires_at) - ref_now).total_seconds()
                if remaining_sec <= handoff_margin_sec:
                    rejected[node.node_id] = (
                        f"remaining session TTL ({remaining_sec:.0f}s) <= "
                        f"preempt_handoff_margin_sec ({handoff_margin_sec}s)"
                    )
                    continue
            if node.connector_kind == ConnectorKind.KAGGLE_PULL.value:
                quota_hrs = (
                    node.weekly_quota_hours
                    if node.weekly_quota_hours is not None
                    else default_kaggle_quota
                )
                if node.weekly_quota_used_hours + estimated_gpu_hours > quota_hrs:
                    rejected[node.node_id] = (
                        f"weekly Kaggle quota exceeded "
                        f"({node.weekly_quota_used_hours:.2f} + {estimated_gpu_hours:.2f} > "
                        f"{quota_hrs:.2f} hrs)"
                    )
                    continue
            elif (
                node.weekly_quota_hours is not None
                and node.weekly_quota_used_hours + estimated_gpu_hours > node.weekly_quota_hours
            ):
                rejected[node.node_id] = (
                    f"weekly quota exceeded "
                    f"({node.weekly_quota_used_hours:.2f} + {estimated_gpu_hours:.2f} > "
                    f"{node.weekly_quota_hours:.2f} hrs)"
                )
                continue

            hourly_rate: float | None
            if sku_hourly_rates is not None and node.hardware_sku in sku_hourly_rates:
                hourly_rate = float(sku_hourly_rates[node.hardware_sku])
            elif node.gpu_cost_per_hour_usd is not None:
                hourly_rate = float(node.gpu_cost_per_hour_usd)
            else:
                hourly_rate = None

            eligible.append((node, hourly_rate))

        if not eligible:
            return RoutingDecision(
                assigned=False,
                node_id=None,
                connector_kind=None,
                hardware_sku=None,
                estimated_cost_usd=None,
                reason=f"No eligible node available for tier '{tier_str}' (all {len(nodes)} rejected).",
                rejected_nodes=rejected,
            )

        is_exploratory = tier_str in _EXPLORATORY_TIERS

        def _exploratory_key(item: tuple[ClusterNode, float | None]) -> tuple[int, int, float, int, str]:
            node, rate = item
            sku_pref = (
                0
                if preferred_hardware_sku is not None and node.hardware_sku == preferred_hardware_sku
                else 1
            )
            ephemeral_pref = 0 if node.dispatch_mode == DispatchMode.PULL_EPHEMERAL.value else 1
            rate_key = rate if rate is not None else float("inf")
            return (sku_pref, ephemeral_pref, rate_key, node.total_gpus, node.node_id)

        def _heavy_key(item: tuple[ClusterNode, float | None]) -> tuple[int, int, int, int, str]:
            node, _ = item
            sku_pref = (
                0
                if preferred_hardware_sku is not None and node.hardware_sku == preferred_hardware_sku
                else 1
            )
            push_pref = 0 if node.dispatch_mode == DispatchMode.PUSH.value else 1
            return (sku_pref, push_pref, -node.free_gpus, -node.total_gpus, node.node_id)

        eligible.sort(key=_exploratory_key if is_exploratory else _heavy_key)
        winner, winner_rate = eligible[0]
        est_cost = winner_rate * estimated_gpu_hours if winner_rate is not None else None
        lane_desc = "exploratory" if is_exploratory else "heavy/persistent"

        return RoutingDecision(
            assigned=True,
            node_id=winner.node_id,
            connector_kind=winner.connector_kind,
            hardware_sku=winner.hardware_sku,
            estimated_cost_usd=est_cost,
            reason=(
                f"Assigned {lane_desc} tier '{tier_str}' to '{winner.node_id}' "
                f"({winner.connector_kind}, {winner.hardware_sku}, free_gpus={winner.free_gpus})."
            ),
            rejected_nodes=rejected,
        )


class CalibrationCanaryManager:
    """Tracks calibrated `EnvFingerprint` hashes so matching stacks skip redundant A/B controls."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def check_fingerprint(
        self,
        fingerprint_hash: str,
        *,
        hardware_sku: str | None = None,
    ) -> CalibrationCanaryDecision:
        """Return whether a shared calibration canary is required for `fingerprint_hash`."""
        with self._db.session() as session:
            row = session.get(EnvFingerprint, fingerprint_hash)
            if row is not None and row.is_calibrated:
                if hardware_sku is not None and row.hardware_sku != hardware_sku:
                    return CalibrationCanaryDecision(
                        canary_required=True,
                        fingerprint_hash=fingerprint_hash,
                        existing_calibrated_hash=row.fingerprint_hash,
                        reason=(
                            f"Hardware SKU drift detected for calibrated fingerprint "
                            f"'{fingerprint_hash}' ({row.hardware_sku} != {hardware_sku})."
                        ),
                    )
                return CalibrationCanaryDecision(
                    canary_required=False,
                    fingerprint_hash=fingerprint_hash,
                    existing_calibrated_hash=row.fingerprint_hash,
                    reason=(
                        f"Matched calibrated fingerprint '{fingerprint_hash}' "
                        f"({row.hardware_sku}); zero A/B control canary required."
                    ),
                )

            existing_stmt = sa.select(EnvFingerprint.fingerprint_hash).where(
                EnvFingerprint.is_calibrated.is_(True)
            )
            if hardware_sku is not None:
                existing_stmt = existing_stmt.where(EnvFingerprint.hardware_sku == hardware_sku)
            existing_hash = session.execute(existing_stmt).scalars().first()

        if row is None:
            return CalibrationCanaryDecision(
                canary_required=True,
                fingerprint_hash=fingerprint_hash,
                existing_calibrated_hash=existing_hash,
                reason=f"Unknown environment fingerprint '{fingerprint_hash}'; run shared calibration canary.",
            )
        return CalibrationCanaryDecision(
            canary_required=True,
            fingerprint_hash=fingerprint_hash,
            existing_calibrated_hash=existing_hash,
            reason=f"Environment fingerprint '{fingerprint_hash}' is not yet calibrated; run shared calibration canary.",
        )

    def mark_calibrated(self, fingerprint_hash: str) -> None:
        """Mark `fingerprint_hash` as calibrated after its shared canary completes."""
        with self._db.session() as session:
            row = session.get(EnvFingerprint, fingerprint_hash)
            if row is None:
                raise KeyError(f"Unknown EnvFingerprint '{fingerprint_hash}'.")
            row.is_calibrated = True
            row.verified_at = datetime.now(UTC)
