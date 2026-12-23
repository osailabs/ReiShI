"""Hugging Face Hub connector for OSAI Labs warm-start asset backfill."""

from __future__ import annotations

import re
from types import TracebackType
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig

HFAssetKind = Literal[
    "base_model",
    "posttrained_model",
    "quality_classifier",
    "vision_jepa",
    "tokenizer",
    "pretrain_dataset",
    "primer_dataset",
    "eval_dataset",
]
HFModality = Literal["text", "code", "vision", "omni", "tabular"]

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="?next"?', re.IGNORECASE)


class HuggingFaceConnectorError(RuntimeError):
    """Raised when a Hugging Face Hub request fails or returns malformed data."""


class HFAssetRecord(BaseModel):
    """Schema-aligned representation of a row in `reishi.hf_assets`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hf_repo_id: str
    hf_revision_sha: str
    asset_kind: HFAssetKind
    modality: HFModality = "text"
    tags: list[str] = Field(default_factory=list)
    card_summary: str | None = None
    metadata_json: dict[str, Any] = Field(default_factory=dict)


def _tokenize_metadata(
    repo_id: str,
    tags: list[str],
    pipeline_tag: str | None,
    card_summary: str | None,
) -> set[str]:
    parts = [repo_id, *tags]
    if pipeline_tag:
        parts.append(pipeline_tag)
    if card_summary:
        parts.append(card_summary)
    combined = " ".join(parts).lower()
    return {tok for tok in _TOKEN_SPLIT_RE.split(combined) if tok}


def classify_hf_asset(
    repo_id: str,
    repo_type: Literal["model", "dataset"],
    tags: list[str],
    *,
    pipeline_tag: str | None = None,
    card_summary: str | None = None,
) -> tuple[HFAssetKind, HFModality]:
    """Classify a Hugging Face model or dataset into `(asset_kind, modality)`."""
    tokens = _tokenize_metadata(repo_id, tags, pipeline_tag, card_summary)
    name_tokens = {tok for tok in _TOKEN_SPLIT_RE.split(repo_id.lower()) if tok}
    tag_tokens = {tok for t in tags for tok in _TOKEN_SPLIT_RE.split(t.lower()) if tok}
    pipeline_lower = (pipeline_tag or "").lower()

    # Modality inference (prioritize explicit repo-name and tag cues).
    modality: HFModality = "text"
    if (name_tokens | tag_tokens) & {"omni", "multimodal"} or pipeline_lower in {
        "image-text-to-text",
        "any-to-any",
    }:
        modality = "omni"
    elif (name_tokens | tag_tokens) & {"sian", "vision", "jepa", "lejepa", "sigreg", "image", "video", "vlm"} or pipeline_lower.startswith("image-"):
        modality = "vision"
    elif (name_tokens | tag_tokens) & {"code", "coding", "programming", "python"}:
        modality = "code"
    elif (name_tokens | tag_tokens) & {"tabular", "dataframe"} or pipeline_lower.startswith("tabular-"):
        modality = "tabular"

    if repo_type == "dataset":
        if (name_tokens | tag_tokens) & {"primer", "curriculum"}:
            return "primer_dataset", modality
        if (name_tokens | tag_tokens) & {"eval", "evaluation", "benchmark", "holdout"}:
            return "eval_dataset", modality
        return "pretrain_dataset", modality

    # Model classification.
    if (
        "classifier" in name_tokens
        or "classifier" in tag_tokens
        or pipeline_lower == "text-classification"
        or "quality-classifier" in repo_id.lower()
    ):
        return "quality_classifier", modality
    if (name_tokens | tag_tokens) & {"sian", "jepa", "lejepa", "sigreg"} or (
        "vision" in tokens and "jepa" in tokens
    ):
        return "vision_jepa", "vision" if modality == "text" else modality
    if name_tokens & {"tokenizer", "rvq", "bpe"} or "tokenizer" in tag_tokens:
        return "tokenizer", modality
    if (name_tokens | tag_tokens) & {"instruct", "sft", "rl", "rlvr", "dpo", "chat", "posttrain", "posttrained"}:
        return "posttrained_model", modality
    return "base_model", modality


def _parse_next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        match = _NEXT_LINK_RE.search(part.strip())
        if match:
            url = match.group(1).strip()
            return url or None
    return None


def _extract_card_summary(item: dict[str, Any]) -> str | None:
    card_data = item.get("cardData")
    if isinstance(card_data, str) and card_data.strip():
        return card_data.strip()[:500]
    if isinstance(card_data, dict):
        for key in ("description", "summary", "model_summary", "pretty_name"):
            val = card_data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:500]
    desc = item.get("description")
    if isinstance(desc, str) and desc.strip():
        return desc.strip()[:500]
    return None


class HuggingFaceConnector:
    """HTTP client for listing and classifying Hugging Face Hub organization assets."""

    def __init__(
        self,
        org: str = "OSAILABS",
        *,
        token: str | None = None,
        base_url: str = "https://huggingface.co",
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.org = org
        self.base_url = base_url.rstrip("/")
        self._token = token.strip() if token else None
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=timeout_sec, transport=transport)
        )

    @classmethod
    def from_config(
        cls,
        cfg: ReishiConfig,
        *,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> HuggingFaceConnector:
        """Construct a connector from `ReishiConfig` (env, local store, or HF CLI token)."""
        return cls(
            org=cfg.huggingface.org,
            token=cfg.resolve_secret(cfg.huggingface.token_env),
            client=client,
            transport=transport,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _fetch_listing(
        self,
        repo_type: Literal["model", "dataset"],
        org: str,
        *,
        max_pages: int = 20,
    ) -> list[HFAssetRecord]:
        if max_pages < 1:
            raise ValueError("max_pages must be at least 1")
        endpoint = "/api/models" if repo_type == "model" else "/api/datasets"
        next_url: str | None = f"{self.base_url}{endpoint}"
        params: dict[str, str] | None = {"author": org, "full": "true"}
        seen_urls: set[str] = set()
        records: list[HFAssetRecord] = []

        for _ in range(max_pages):
            if next_url is None or next_url in seen_urls:
                break
            seen_urls.add(next_url)

            try:
                response = self._client.get(
                    next_url,
                    params=params,
                    headers=self._headers(),
                )
            except httpx.HTTPError as exc:
                raise HuggingFaceConnectorError(
                    f"Failed to query Hugging Face {endpoint} for org '{org}': {exc}"
                ) from exc
            # Subsequent pagination links from HF already include their query string/cursor.
            params = None

            if response.status_code >= 400:
                raise HuggingFaceConnectorError(
                    f"Hugging Face {endpoint} returned HTTP {response.status_code}: "
                    f"{response.text[:200]}"
                )

            try:
                payload = response.json()
            except ValueError as exc:
                raise HuggingFaceConnectorError(
                    f"Hugging Face {endpoint} returned invalid JSON: {exc}"
                ) from exc

            if not isinstance(payload, list):
                raise HuggingFaceConnectorError(
                    f"Hugging Face {endpoint} returned unexpected payload type: {type(payload).__name__}"
                )

            for idx, item in enumerate(payload):
                if not isinstance(item, dict):
                    raise HuggingFaceConnectorError(
                        f"Hugging Face {endpoint} item {idx} is not an object"
                    )
                repo_id_raw = item.get("id") or item.get("modelId")
                if not isinstance(repo_id_raw, str) or not repo_id_raw.strip():
                    raise HuggingFaceConnectorError(
                        f"Hugging Face {endpoint} item {idx} is missing repo id"
                    )
                repo_id = repo_id_raw.strip()

                sha_raw = item.get("sha")
                if not isinstance(sha_raw, str) or not sha_raw.strip():
                    raise HuggingFaceConnectorError(
                        f"Hugging Face {endpoint} repo '{repo_id}' is missing revision sha"
                    )
                revision_sha = sha_raw.strip()

                raw_tags = item.get("tags")
                tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
                pipeline_raw = item.get("pipeline_tag")
                pipeline_tag = str(pipeline_raw) if isinstance(pipeline_raw, str) else None
                card_summary = _extract_card_summary(item)

                asset_kind, modality = classify_hf_asset(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    tags=tags,
                    pipeline_tag=pipeline_tag,
                    card_summary=card_summary,
                )

                metadata: dict[str, Any] = {
                    "repo_type": repo_type,
                    "private": bool(item.get("private", False)),
                    "gated": item.get("gated", False),
                    "downloads": item.get("downloads"),
                    "likes": item.get("likes"),
                    "pipeline_tag": pipeline_tag,
                    "library_name": item.get("library_name"),
                    "last_modified": item.get("lastModified"),
                }
                if "cardData" in item:
                    metadata["card_data"] = item["cardData"]

                records.append(
                    HFAssetRecord(
                        hf_repo_id=repo_id,
                        hf_revision_sha=revision_sha,
                        asset_kind=asset_kind,
                        modality=modality,
                        tags=tags,
                        card_summary=card_summary,
                        metadata_json=metadata,
                    )
                )

            next_url = _parse_next_link(response.headers.get("Link"))

        return records

    def list_org_assets(self, org: str | None = None, *, max_pages: int = 20) -> list[HFAssetRecord]:
        """List and classify all models and datasets published by `org`."""
        target_org = (org or self.org).strip()
        if not target_org:
            raise ValueError("Hugging Face organization name must not be empty")
        models = self._fetch_listing("model", target_org, max_pages=max_pages)
        datasets = self._fetch_listing("dataset", target_org, max_pages=max_pages)
        return [*models, *datasets]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HuggingFaceConnector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
