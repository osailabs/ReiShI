"""Scoped HMAC-signed lease tokens and quota guards for ephemeral pull-workers."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, ValidationError

from reishi.common.enums import ConnectorKind
from reishi.common.provenance import canonical_json


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class WorkerScope(StrEnum):
    POLL_JOB = "poll_job"
    FETCH_PATCH = "fetch_patch"
    UPLOAD_TELEMETRY = "upload_telemetry"
    UPLOAD_CHECKPOINT = "upload_checkpoint"
    HEARTBEAT = "heartbeat"


class LeaseAuthError(PermissionError):
    """Raised when an ephemeral worker lease token is malformed, forged, expired, or unauthorized."""


class WorkerLeaseClaims(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    token_id: str
    node_id: str
    run_id: str | None = None
    connector_kind: ConnectorKind
    scopes: list[WorkerScope]
    issued_at: datetime
    expires_at: datetime


class WorkerLeaseManager:
    """Issues and verifies short-lived HMAC-SHA256 lease tokens for Colab/Kaggle pull-workers."""

    def __init__(
        self,
        signing_secret: str,
        *,
        default_ttl_sec: int = 43200,
        preempt_handoff_margin_sec: int = 600,
    ) -> None:
        if not signing_secret or not signing_secret.strip():
            raise ValueError("signing_secret must not be empty")
        if default_ttl_sec <= 0:
            raise ValueError("default_ttl_sec must be positive")
        if preempt_handoff_margin_sec < 0:
            raise ValueError("preempt_handoff_margin_sec must be non-negative")
        self._secret_bytes = signing_secret.encode("utf-8")
        self.default_ttl_sec = default_ttl_sec
        self.preempt_handoff_margin_sec = preempt_handoff_margin_sec

    def _sign(self, payload_b64: str) -> str:
        return hmac.new(
            self._secret_bytes,
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()

    def issue_token(
        self,
        node_id: str,
        connector_kind: ConnectorKind,
        scopes: Sequence[WorkerScope],
        *,
        run_id: str | None = None,
        ttl_sec: int | None = None,
        now: datetime | None = None,
    ) -> tuple[str, WorkerLeaseClaims]:
        """Mint a compact signed lease token `<base64url_json>.<hmac_sha256_hex>`."""
        cleaned_node = node_id.strip()
        if not cleaned_node:
            raise ValueError("node_id must not be empty")
        deduped_scopes = list(dict.fromkeys(scopes))
        if not deduped_scopes:
            raise ValueError("at least one WorkerScope is required")
        effective_ttl = self.default_ttl_sec if ttl_sec is None else ttl_sec
        if effective_ttl <= 0:
            raise ValueError("ttl_sec must be positive")

        issued_at = _ensure_utc(now if now is not None else datetime.now(UTC))
        expires_at = issued_at + timedelta(seconds=effective_ttl)
        claims = WorkerLeaseClaims(
            token_id=uuid.uuid4().hex,
            node_id=cleaned_node,
            run_id=run_id,
            connector_kind=connector_kind,
            scopes=deduped_scopes,
            issued_at=issued_at,
            expires_at=expires_at,
        )
        raw_json = canonical_json(claims.model_dump(mode="json")).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(raw_json).rstrip(b"=").decode("ascii")
        signature = self._sign(payload_b64)
        return f"{payload_b64}.{signature}", claims

    def verify_token(
        self,
        token: str,
        *,
        required_scope: WorkerScope | None = None,
        required_run_id: str | None = None,
        now: datetime | None = None,
    ) -> WorkerLeaseClaims:
        """Verify token format, HMAC signature, expiry, scope, and optional `run_id` binding."""
        if not isinstance(token, str):
            raise LeaseAuthError("Lease token must be a string")
        parts = token.split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise LeaseAuthError("Malformed lease token format")

        payload_b64, sig_hex = parts
        expected_sig = self._sign(payload_b64)
        if not hmac.compare_digest(sig_hex, expected_sig):
            raise LeaseAuthError("Invalid lease token signature")

        padding = "=" * (-len(payload_b64) % 4)
        try:
            raw_bytes = base64.urlsafe_b64decode(payload_b64 + padding)
            decoded = json.loads(raw_bytes.decode("utf-8"))
            claims = WorkerLeaseClaims.model_validate(decoded)
        except (binascii.Error, UnicodeDecodeError, ValueError, ValidationError) as exc:
            raise LeaseAuthError(f"Invalid lease token payload: {exc}") from exc

        current = _ensure_utc(now if now is not None else datetime.now(UTC))
        if current >= _ensure_utc(claims.expires_at):
            raise LeaseAuthError("Lease token has expired")

        if required_scope is not None and required_scope not in claims.scopes:
            raise LeaseAuthError(f"Lease token missing required scope '{required_scope}'")

        if required_run_id is not None and claims.run_id != required_run_id:
            raise LeaseAuthError(
                f"Lease token run_id '{claims.run_id}' does not match required '{required_run_id}'"
            )

        return claims

    def should_handoff_before_expiry(
        self,
        session_expires_at: datetime,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Return True when remaining session time is within `preempt_handoff_margin_sec`."""
        current = _ensure_utc(now if now is not None else datetime.now(UTC))
        remaining_sec = (_ensure_utc(session_expires_at) - current).total_seconds()
        return remaining_sec <= self.preempt_handoff_margin_sec

    def check_kaggle_quota(
        self,
        weekly_quota_hours: float,
        weekly_quota_used_hours: float,
        requested_hours: float,
    ) -> tuple[bool, float]:
        """Enforce Kaggle weekly GPU/TPU quota caps; returns `(allowed, remaining_hours)`."""
        if weekly_quota_hours < 0.0 or weekly_quota_used_hours < 0.0 or requested_hours < 0.0:
            raise ValueError("Quota hours must be non-negative")
        remaining = max(0.0, weekly_quota_hours - weekly_quota_used_hours)
        allowed = requested_hours <= remaining
        return allowed, remaining
