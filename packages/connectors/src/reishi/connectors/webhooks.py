"""Layer 2 push webhook notifier for ReiShI (Generic signed JSON, Discord embeds, Slack blocks).

Never raises out of `send_event()` so notification delivery failures can never disrupt
training runs, daemon ticks, or API responses. Never exposes raw webhook URLs or secrets.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import NotificationsConfig, ReishiConfig

WebhookEventKind = Literal[
    "frontier_promotion",
    "critical_integrity",
    "approval_requested",
    "graduation_pr",
    "run_failure",
    "test",
]
WebhookFormat = Literal["auto", "generic", "discord", "slack"]
ResolvedWebhookFormat = Literal["generic", "discord", "slack"]
WebhookSeverity = Literal["info", "success", "warning", "critical"]

_DISCORD_COLORS: dict[WebhookSeverity, int] = {
    "success": 0x10B981,
    "info": 0x93B4FF,
    "warning": 0xF59E0B,
    "critical": 0xF43F5E,
}

_SEVERITY_TAG: dict[WebhookSeverity, str] = {
    "success": "[OK]",
    "info": "[INFO]",
    "warning": "[WARN]",
    "critical": "[CRITICAL]",
}


class WebhookDeliveryResult(BaseModel):
    """Structured delivery outcome returned by `WebhookNotifier.send_event`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_kind: WebhookEventKind
    delivered: bool
    skipped_reason: str | None = None
    status_code: int | None = None
    format_used: ResolvedWebhookFormat = "generic"
    endpoint_masked: str | None = None
    error: str | None = None
    sent_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def mask_webhook_url(url: str | None) -> str | None:
    """Return scheme + host + masked path without leaking webhook tokens."""
    if not url or not url.strip():
        return None
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return "***invalid-url***"
    parts = [p for p in parsed.path.split("/") if p]
    if not parts:
        return f"{parsed.scheme}://{parsed.netloc}/***"
    prefix = "/".join(parts[: min(2, len(parts))])
    return f"{parsed.scheme}://{parsed.netloc}/{prefix}/***"


def detect_webhook_format(url: str, configured: WebhookFormat = "auto") -> ResolvedWebhookFormat:
    """Resolve `auto` format from host/path or honor explicit format."""
    if configured != "auto":
        return configured
    lower = url.lower()
    if "discord.com/api/webhooks" in lower or "discordapp.com/api/webhooks" in lower:
        return "discord"
    if "hooks.slack.com/" in lower:
        return "slack"
    return "generic"


def _build_payload(
    *,
    fmt: ResolvedWebhookFormat,
    lab_name: str,
    event_kind: WebhookEventKind,
    title: str,
    message: str,
    severity: WebhookSeverity,
    metadata: Mapping[str, Any],
    sent_at: str,
) -> dict[str, Any]:
    clean_meta = {
        str(k): v
        for k, v in metadata.items()
        if v is not None and str(v).strip() != ""
    }
    if fmt == "discord":
        fields = [
            {
                "name": str(k)[:100],
                "value": str(v)[:500],
                "inline": len(str(v)) <= 36,
            }
            for k, v in list(clean_meta.items())[:12]
        ]
        return {
            "username": f"ReiShI · {lab_name}",
            "embeds": [
                {
                    "title": f"{_SEVERITY_TAG[severity]} {title}"[:256],
                    "description": message[:2000],
                    "color": _DISCORD_COLORS[severity],
                    "fields": fields,
                    "footer": {"text": f"ReiShI ({lab_name}) · {event_kind}"},
                    "timestamp": sent_at,
                }
            ],
        }

    if fmt == "slack":
        meta_lines = "\n".join(f"• *{k}:* `{v}`" for k, v in list(clean_meta.items())[:12])
        blocks: list[dict[str, Any]] = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{_SEVERITY_TAG[severity]} {title}"[:150],
                },
            },
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": message[:2800]},
            },
        ]
        if meta_lines:
            blocks.append(
                {
                    "type": "section",
                    "text": {"type": "mrkdwn", "text": meta_lines[:2800]},
                }
            )
        blocks.append(
            {
                "type": "context",
                "elements": [
                    {
                        "type": "mrkdwn",
                        "text": f"ReiShI · *{lab_name}* · `{event_kind}` · {sent_at}",
                    }
                ],
            }
        )
        return {
            "text": f"[{lab_name}] {title}: {message}",
            "blocks": blocks,
        }

    return {
        "schema_version": "reishi.webhook.v1",
        "lab_name": lab_name,
        "event_kind": event_kind,
        "severity": severity,
        "title": title,
        "message": message,
        "metadata": clean_meta,
        "sent_at": sent_at,
    }


class WebhookNotifier:
    """Non-blocking, secret-safe HTTP webhook sender for ReiShI automation alerts."""

    def __init__(
        self,
        cfg: ReishiConfig,
        *,
        base_dir: Path | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._cfg = cfg
        self._ncfg: NotificationsConfig = cfg.notifications
        self._base_dir = base_dir
        self._url_override = webhook_url
        self._secret_override = webhook_secret
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(
                timeout=httpx.Timeout(self._ncfg.timeout_sec),
                transport=transport,
            )
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> WebhookNotifier:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _resolve_url(self) -> str | None:
        if self._url_override is not None:
            cleaned = self._url_override.strip()
            return cleaned or None
        env_val = self._cfg.resolve_secret(
            self._ncfg.webhook_url_env,
            base_dir=self._base_dir,
        )
        if env_val:
            return env_val.strip() or None
        direct = self._ncfg.webhook_url.strip()
        return direct or None

    def _resolve_secret(self) -> str | None:
        if self._secret_override is not None:
            cleaned = self._secret_override.strip()
            return cleaned or None
        return self._cfg.resolve_secret(
            self._ncfg.webhook_secret_env,
            base_dir=self._base_dir,
        )

    def is_event_enabled(self, event_kind: WebhookEventKind) -> bool:
        if event_kind == "test":
            return True
        if not self._ncfg.enabled:
            return False
        mapping = {
            "frontier_promotion": self._ncfg.notify_on_frontier_promotion,
            "critical_integrity": self._ncfg.notify_on_critical_integrity,
            "approval_requested": self._ncfg.notify_on_approval_requested,
            "run_failure": self._ncfg.notify_on_run_failure,
            "graduation_pr": self._ncfg.notify_on_graduation_pr,
        }
        return bool(mapping.get(event_kind, True))

    def status(self) -> dict[str, Any]:
        """Return non-sensitive webhook configuration status for UI/API/MCP."""
        url = self._resolve_url()
        fmt = detect_webhook_format(url, self._ncfg.webhook_format) if url else (
            "generic" if self._ncfg.webhook_format == "auto" else self._ncfg.webhook_format
        )
        return {
            "enabled": bool(self._ncfg.enabled),
            "configured": url is not None,
            "endpoint_masked": mask_webhook_url(url),
            "webhook_format": self._ncfg.webhook_format,
            "resolved_format": fmt,
            "signing_configured": self._resolve_secret() is not None,
            "webhook_url_env": self._ncfg.webhook_url_env,
            "events": {
                "frontier_promotion": self._ncfg.notify_on_frontier_promotion,
                "critical_integrity": self._ncfg.notify_on_critical_integrity,
                "approval_requested": self._ncfg.notify_on_approval_requested,
                "run_failure": self._ncfg.notify_on_run_failure,
                "graduation_pr": self._ncfg.notify_on_graduation_pr,
            },
            "github_auto_open_graduation_prs": bool(self._cfg.github.auto_open_graduation_prs),
            "github_target_recipe_repo": self._cfg.github.target_recipe_repo,
        }

    def send_event(
        self,
        event_kind: WebhookEventKind,
        *,
        title: str,
        message: str,
        severity: WebhookSeverity = "info",
        metadata: Mapping[str, Any] | None = None,
        force: bool = False,
    ) -> WebhookDeliveryResult:
        """Send a webhook notification safely without raising on HTTP/network errors."""
        now_iso = datetime.now(UTC).isoformat()
        url = self._resolve_url()
        masked = mask_webhook_url(url)

        if not force and not self.is_event_enabled(event_kind):
            return WebhookDeliveryResult(
                event_kind=event_kind,
                delivered=False,
                skipped_reason="notifications_disabled_or_event_muted",
                endpoint_masked=masked,
                sent_at=now_iso,
            )
        if not url:
            return WebhookDeliveryResult(
                event_kind=event_kind,
                delivered=False,
                skipped_reason="webhook_url_not_configured",
                endpoint_masked=None,
                sent_at=now_iso,
            )

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return WebhookDeliveryResult(
                event_kind=event_kind,
                delivered=False,
                endpoint_masked=masked,
                error="Webhook URL must use http:// or https:// with a valid host.",
                sent_at=now_iso,
            )

        fmt = detect_webhook_format(url, self._ncfg.webhook_format)
        payload = _build_payload(
            fmt=fmt,
            lab_name=self._cfg.profile.lab_name,
            event_kind=event_kind,
            title=title,
            message=message,
            severity=severity,
            metadata=metadata or {},
            sent_at=now_iso,
        )
        body_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": "ReiShI-WebhookNotifier/0.1",
            "X-Reishi-Event": event_kind,
        }
        secret = self._resolve_secret()
        if secret:
            sig = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).hexdigest()
            headers["X-Reishi-Signature"] = f"sha256={sig}"

        try:
            resp = self._client.post(url, content=body_bytes, headers=headers)
            ok = 200 <= resp.status_code < 300
            return WebhookDeliveryResult(
                event_kind=event_kind,
                delivered=ok,
                status_code=resp.status_code,
                format_used=fmt,
                endpoint_masked=masked,
                error=None if ok else f"HTTP {resp.status_code}: {resp.text[:240]}",
                sent_at=now_iso,
            )
        except Exception as exc:
            return WebhookDeliveryResult(
                event_kind=event_kind,
                delivered=False,
                format_used=fmt,
                endpoint_masked=masked,
                error=str(exc)[:300],
                sent_at=now_iso,
            )


__all__ = [
    "ResolvedWebhookFormat",
    "WebhookDeliveryResult",
    "WebhookEventKind",
    "WebhookFormat",
    "WebhookNotifier",
    "WebhookSeverity",
    "detect_webhook_format",
    "mask_webhook_url",
]
