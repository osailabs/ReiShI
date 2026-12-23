"""Pluggable AI model provider adapters and role-based failover router."""

from __future__ import annotations

import email.utils
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import ProviderKind

_RATE_LIMIT_RE = re.compile(
    r"(rate[\s_-]?limit|too many requests|quota exceeded|\b429\b)",
    re.IGNORECASE,
)
_RETRY_AFTER_TEXT_RE = re.compile(
    r"retry[-_\s]?after[:\s]+([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_retry_after_header(value: str | None, default_sec: float, now: datetime) -> float:
    if not value:
        return default_sec
    stripped = value.strip()
    try:
        parsed_sec = float(stripped)
        return max(0.0, parsed_sec)
    except ValueError:
        pass
    try:
        retry_dt = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError):
        return default_sec
    delta = (_ensure_utc(retry_dt) - _ensure_utc(now)).total_seconds()
    return max(0.0, delta)


class ProviderError(RuntimeError):
    """Base error raised when a model provider request fails."""

    def __init__(self, provider_id: str, message: str) -> None:
        self.provider_id = provider_id
        super().__init__(f"[{provider_id}] {message}")


class ProviderRateLimitError(ProviderError):
    """Raised when a model provider signals HTTP 429 or subscription rate limiting."""

    def __init__(self, provider_id: str, retry_after_sec: float, message: str = "rate limited") -> None:
        self.retry_after_sec = max(0.0, retry_after_sec)
        super().__init__(provider_id, f"{message} (retry after {self.retry_after_sec:.1f}s)")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChatMessage(_StrictModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ModelCompletionRequest(_StrictModel):
    messages: list[ChatMessage]
    model: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = Field(default=None, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelCompletionResponse(_StrictModel):
    provider_id: str
    model: str
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ProviderHealth(_StrictModel):
    provider_id: str
    provider_kind: ProviderKind
    status: Literal["healthy", "rate_limited", "offline"]
    detail: str | None = None
    quota_window_reset_at: datetime | None = None


@runtime_checkable
class ModelProviderAdapter(Protocol):
    """Uniform protocol implemented by ACP/AGY CLI, local OpenAI-compat, and direct API adapters."""

    provider_id: str
    provider_kind: ProviderKind

    def complete(self, request: ModelCompletionRequest) -> ModelCompletionResponse: ...

    def health_check(self) -> ProviderHealth: ...


class OpenAICompatProvider:
    """Adapter for OpenAI-compatible HTTP endpoints (`local_openai_compat` and `direct_api`)."""

    def __init__(
        self,
        provider_id: str,
        base_url: str,
        default_model: str,
        *,
        provider_kind: ProviderKind = ProviderKind.LOCAL_OPENAI_COMPAT,
        api_key: str | None = None,
        timeout_sec: float = 60.0,
        default_retry_after_sec: float = 60.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError(f"base_url must not be empty for provider '{provider_id}'")
        self.provider_id = provider_id
        self.provider_kind = provider_kind
        self.base_url = cleaned_url
        self.default_model = default_model
        self._api_key = api_key.strip() if api_key else None
        self._default_retry_after_sec = default_retry_after_sec
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout_sec, transport=transport)
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def complete(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        model = request.model or self.default_model
        payload: dict[str, Any] = {
            "model": model,
            "messages": [msg.model_dump() for msg in request.messages],
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise ProviderError(self.provider_id, f"HTTP request failed: {exc}") from exc

        if response.status_code == 429:
            retry_after = _parse_retry_after_header(
                response.headers.get("Retry-After"),
                self._default_retry_after_sec,
                datetime.now(UTC),
            )
            raise ProviderRateLimitError(
                self.provider_id,
                retry_after,
                response.text[:200].strip() or "HTTP 429 rate limited",
            )

        if response.status_code >= 400:
            raise ProviderError(
                self.provider_id,
                f"HTTP {response.status_code}: {response.text[:200]}",
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(self.provider_id, f"Invalid JSON response: {exc}") from exc

        if not isinstance(data, dict):
            raise ProviderError(self.provider_id, "Completion response is not a JSON object")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError(self.provider_id, "Completion response missing choices[0]")

        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ProviderError(self.provider_id, "Completion response missing message.content")

        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")
        resolved_model = str(data.get("model") or model)

        return ModelCompletionResponse(
            provider_id=self.provider_id,
            model=resolved_model,
            content=message["content"],
            input_tokens=(
                input_tokens
                if isinstance(input_tokens, int) and not isinstance(input_tokens, bool)
                else None
            ),
            output_tokens=(
                output_tokens
                if isinstance(output_tokens, int) and not isinstance(output_tokens, bool)
                else None
            ),
            raw=data,
        )

    def health_check(self) -> ProviderHealth:
        try:
            response = self._client.get(
                f"{self.base_url}/models",
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            return ProviderHealth(
                provider_id=self.provider_id,
                provider_kind=self.provider_kind,
                status="offline",
                detail=str(exc),
            )

        if response.status_code == 429:
            now = datetime.now(UTC)
            retry_after = _parse_retry_after_header(
                response.headers.get("Retry-After"),
                self._default_retry_after_sec,
                now,
            )
            return ProviderHealth(
                provider_id=self.provider_id,
                provider_kind=self.provider_kind,
                status="rate_limited",
                detail=f"HTTP 429 (retry after {retry_after:.1f}s)",
                quota_window_reset_at=now + timedelta(seconds=retry_after),
            )

        if response.status_code >= 400:
            return ProviderHealth(
                provider_id=self.provider_id,
                provider_kind=self.provider_kind,
                status="offline",
                detail=f"HTTP {response.status_code}",
            )

        return ProviderHealth(
            provider_id=self.provider_id,
            provider_kind=self.provider_kind,
            status="healthy",
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OpenAICompatProvider:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AcpAgyCliProvider:
    """Cross-OS subprocess adapter for ACP / Antigravity CLI subscription harnesses."""

    def __init__(
        self,
        provider_id: str,
        command: str,
        default_model: str = "acp-default",
        *,
        timeout_sec: float = 120.0,
        pass_via_stdin: bool = True,
        default_retry_after_sec: float = 60.0,
    ) -> None:
        argv = shlex.split(command, posix=(os.name != "nt"))
        if not argv:
            raise ValueError(f"command must not be empty for provider '{provider_id}'")
        self.provider_id = provider_id
        self.provider_kind = ProviderKind.ACP_AGY
        self.command = command
        self._argv = argv
        self.default_model = default_model
        self.timeout_sec = timeout_sec
        self.pass_via_stdin = pass_via_stdin
        self._default_retry_after_sec = default_retry_after_sec

    @staticmethod
    def _format_prompt(request: ModelCompletionRequest) -> str:
        if len(request.messages) == 1 and request.messages[0].role == "user":
            return request.messages[0].content
        return "\n\n".join(f"{msg.role.upper()}: {msg.content}" for msg in request.messages)

    def _parse_cli_retry_after(self, text: str) -> float:
        match = _RETRY_AFTER_TEXT_RE.search(text)
        if not match:
            return self._default_retry_after_sec
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            return self._default_retry_after_sec

    def complete(self, request: ModelCompletionRequest) -> ModelCompletionResponse:
        prompt = self._format_prompt(request)
        cmd = self._argv if self.pass_via_stdin else [*self._argv, prompt]
        stdin_data = prompt if self.pass_via_stdin else None

        try:
            result = subprocess.run(
                cmd,
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                check=False,
                shell=False,
            )
        except FileNotFoundError as exc:
            raise ProviderError(
                self.provider_id,
                f"CLI executable not found: {self._argv[0]}",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ProviderError(
                self.provider_id,
                f"CLI timed out after {self.timeout_sec:.1f}s",
            ) from exc
        except OSError as exc:
            raise ProviderError(self.provider_id, f"CLI invocation failed: {exc}") from exc

        if result.returncode != 0:
            combined_err = f"{result.stderr}\n{result.stdout}".strip()
            if _RATE_LIMIT_RE.search(combined_err):
                retry_after = self._parse_cli_retry_after(combined_err)
                raise ProviderRateLimitError(
                    self.provider_id,
                    retry_after,
                    combined_err[:200] or f"CLI exit {result.returncode}",
                )
            raise ProviderError(
                self.provider_id,
                f"CLI exited with code {result.returncode}: {combined_err[:200]}",
            )

        return ModelCompletionResponse(
            provider_id=self.provider_id,
            model=request.model or self.default_model,
            content=result.stdout.strip(),
            raw={"returncode": result.returncode, "stderr": result.stderr.strip()},
        )

    def health_check(self) -> ProviderHealth:
        executable = self._argv[0]
        resolved = shutil.which(executable)
        if resolved is None:
            candidate = Path(executable)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                resolved = str(candidate)

        if resolved is None:
            return ProviderHealth(
                provider_id=self.provider_id,
                provider_kind=self.provider_kind,
                status="offline",
                detail=f"Executable not found on PATH: {executable}",
            )

        return ProviderHealth(
            provider_id=self.provider_id,
            provider_kind=self.provider_kind,
            status="healthy",
            detail=resolved,
        )


class ModelProviderRouter:
    """Routes completion requests by agent role with automatic rate-limit failover."""

    def __init__(
        self,
        providers: dict[str, ModelProviderAdapter],
        role_routing: dict[str, list[str]],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._providers = dict(providers)
        self._role_routing = {role: list(order) for role, order in role_routing.items()}
        self._clock = clock if clock is not None else (lambda: datetime.now(UTC))
        self._status: dict[str, Literal["healthy", "rate_limited", "offline"]] = {
            pid: "healthy" for pid in self._providers
        }
        self._quota_reset_at: dict[str, datetime | None] = {
            pid: None for pid in self._providers
        }
        self._detail: dict[str, str | None] = {pid: None for pid in self._providers}

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        *,
        clients: dict[str, httpx.Client] | None = None,
        transports: dict[str, httpx.BaseTransport] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> ModelProviderRouter:
        """Build a router directly from `ReishiConfig.model_providers`."""
        adapters: dict[str, ModelProviderAdapter] = {}
        client_map = clients or {}
        transport_map = transports or {}

        for provider_id, entry in cfg.model_providers.providers().items():
            if entry.kind == ProviderKind.ACP_AGY:
                if not entry.command:
                    raise ValueError(
                        f"ACP/AGY provider '{provider_id}' requires 'command' to be configured"
                    )
                adapters[provider_id] = AcpAgyCliProvider(
                    provider_id=provider_id,
                    command=entry.command,
                    default_model=entry.default_model or "acp-default",
                )
            else:
                if not entry.base_url:
                    raise ValueError(
                        f"OpenAI-compatible provider '{provider_id}' requires 'base_url' to be configured"
                    )
                adapters[provider_id] = OpenAICompatProvider(
                    provider_id=provider_id,
                    base_url=entry.base_url,
                    default_model=entry.default_model or "default",
                    provider_kind=entry.kind,
                    api_key=cfg.resolve_env_secret(entry.api_key_env),
                    client=client_map.get(provider_id),
                    transport=transport_map.get(provider_id),
                )

        return cls(
            providers=adapters,
            role_routing=cfg.model_providers.role_routing,
            clock=clock,
        )

    def _now(self) -> datetime:
        return _ensure_utc(self._clock())

    def _refresh_cooldown(self, provider_id: str, now: datetime) -> None:
        if self._status.get(provider_id) != "rate_limited":
            return
        reset_at = self._quota_reset_at.get(provider_id)
        if reset_at is not None and now >= _ensure_utc(reset_at):
            self._status[provider_id] = "healthy"
            self._quota_reset_at[provider_id] = None
            self._detail[provider_id] = None

    def mark_rate_limited(
        self,
        provider_id: str,
        retry_after_sec: float,
        detail: str | None = None,
    ) -> None:
        if provider_id not in self._providers:
            raise KeyError(f"Unknown provider '{provider_id}'")
        cooldown = max(0.0, retry_after_sec)
        self._status[provider_id] = "rate_limited"
        self._quota_reset_at[provider_id] = self._now() + timedelta(seconds=cooldown)
        self._detail[provider_id] = detail

    def mark_offline(self, provider_id: str, detail: str | None = None) -> None:
        if provider_id not in self._providers:
            raise KeyError(f"Unknown provider '{provider_id}'")
        self._status[provider_id] = "offline"
        self._quota_reset_at[provider_id] = None
        self._detail[provider_id] = detail

    def mark_healthy(self, provider_id: str) -> None:
        if provider_id not in self._providers:
            raise KeyError(f"Unknown provider '{provider_id}'")
        self._status[provider_id] = "healthy"
        self._quota_reset_at[provider_id] = None
        self._detail[provider_id] = None

    def complete_for_role(
        self,
        role: str,
        request: ModelCompletionRequest,
    ) -> ModelCompletionResponse:
        """Complete a request using the primary provider or next healthy fallback for `role`."""
        chain = self._role_routing.get(role)
        if not chain:
            raise ProviderError(role, f"No providers configured for role '{role}'")

        now = self._now()
        errors: list[str] = []

        for provider_id in chain:
            adapter = self._providers.get(provider_id)
            if adapter is None:
                errors.append(f"{provider_id}: unregistered")
                continue

            self._refresh_cooldown(provider_id, now)
            status = self._status[provider_id]
            if status == "offline":
                errors.append(f"{provider_id}: offline")
                continue
            if status == "rate_limited":
                reset_at = self._quota_reset_at[provider_id]
                reset_str = reset_at.isoformat() if reset_at is not None else "unknown"
                errors.append(f"{provider_id}: rate_limited until {reset_str}")
                continue

            try:
                response = adapter.complete(request)
            except ProviderRateLimitError as exc:
                self.mark_rate_limited(provider_id, exc.retry_after_sec, str(exc))
                errors.append(str(exc))
                continue
            except ProviderError as exc:
                self._detail[provider_id] = str(exc)
                errors.append(str(exc))
                continue

            self._status[provider_id] = "healthy"
            self._quota_reset_at[provider_id] = None
            self._detail[provider_id] = None
            return response

        raise ProviderError(
            role,
            f"All providers failed or unavailable for role '{role}': {'; '.join(errors)}",
        )

    def provider_statuses(self, *, run_health_checks: bool = False) -> list[ProviderHealth]:
        """Return health status for all registered providers (refreshing expired cooldowns)."""
        now = self._now()
        statuses: list[ProviderHealth] = []
        for provider_id, adapter in self._providers.items():
            self._refresh_cooldown(provider_id, now)
            if run_health_checks and self._status[provider_id] != "rate_limited":
                health = adapter.health_check()
                self._status[provider_id] = health.status
                self._quota_reset_at[provider_id] = health.quota_window_reset_at
                self._detail[provider_id] = health.detail
                statuses.append(health)
            else:
                statuses.append(
                    ProviderHealth(
                        provider_id=provider_id,
                        provider_kind=adapter.provider_kind,
                        status=self._status[provider_id],
                        detail=self._detail[provider_id],
                        quota_window_reset_at=self._quota_reset_at[provider_id],
                    )
                )
        return statuses

    def close(self) -> None:
        """Close any underlying providers that manage HTTP clients or resources."""
        for adapter in self._providers.values():
            closer = getattr(adapter, "close", None)
            if callable(closer):
                closer()

    def __enter__(self) -> ModelProviderRouter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
