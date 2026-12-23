"""Bidirectional Hugging Face dataset streaming specs and artifact publishing helpers."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.connectors.hf_connector import HuggingFaceConnectorError

HFRepoType = Literal["model", "dataset"]
_HASH_CHUNK_BYTES = 65536


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HFDatasetStreamSpec(_StrictModel):
    repo_id: str
    revision: str = "main"
    split: str = "train"
    streaming_url: str
    role: str


class HFModelCardMetadata(_StrictModel):
    model_name: str
    repo_id: str
    base_git_sha: str
    run_id: str
    experiment_short_code: str
    eval_suite_id: str
    bpb: float
    m_flop: float
    m_wallclock: float | None = None
    dataset_snapshot_id: str | None = None
    env_fingerprint_hash: str | None = None
    license: str = "apache-2.0"
    tags: list[str] = Field(default_factory=list)


class HFPublishPlan(_StrictModel):
    repo_id: str
    repo_type: HFRepoType
    private: bool
    files: list[dict[str, Any]]
    model_card_markdown: str
    total_bytes: int


class HFPublishReceipt(_StrictModel):
    repo_id: str
    repo_type: HFRepoType
    dry_run: bool
    created_repo: bool
    uploaded_files: list[str]
    commit_url: str | None = None
    sha256_by_file: dict[str, str]


def resolve_pretrain_dataset_specs(cfg: ReishiConfig) -> list[HFDatasetStreamSpec]:
    """Build streaming specs for configured pretraining datasets and quality classifier."""
    specs: list[HFDatasetStreamSpec] = []
    for raw_repo in cfg.huggingface.pretrain_dataset_repos:
        repo_id = raw_repo.strip()
        if not repo_id:
            continue
        specs.append(
            HFDatasetStreamSpec(
                repo_id=repo_id,
                revision="main",
                split="train",
                streaming_url=f"https://huggingface.co/datasets/{repo_id}/resolve/main",
                role="pretrain_dataset",
            )
        )

    classifier_repo = cfg.huggingface.quality_classifier_repo.strip()
    if classifier_repo:
        specs.append(
            HFDatasetStreamSpec(
                repo_id=classifier_repo,
                revision="main",
                split="train",
                streaming_url=f"https://huggingface.co/{classifier_repo}/resolve/main",
                role="quality_classifier",
            )
        )
    return specs


def _yaml_scalar(value: str) -> str:
    return json.dumps(value)


def render_model_card(meta: HFModelCardMetadata) -> str:
    """Render a Hugging Face README.md model card with YAML frontmatter and provenance."""
    deduped_tags = list(dict.fromkeys([t.strip() for t in meta.tags if t.strip()]))
    frontmatter_lines = [
        "---",
        f"license: {_yaml_scalar(meta.license)}",
        f"library_name: {_yaml_scalar('reishi')}",
    ]
    if deduped_tags:
        frontmatter_lines.append("tags:")
        for tag in deduped_tags:
            frontmatter_lines.append(f"  - {_yaml_scalar(tag)}")
    frontmatter_lines.append("---")

    wallclock_str = f"{meta.m_wallclock:.4f}" if meta.m_wallclock is not None else "n/a"
    dataset_str = meta.dataset_snapshot_id or "n/a"
    env_hash_str = meta.env_fingerprint_hash or "n/a"

    body_lines = [
        "",
        f"# {meta.model_name}",
        "",
        "## Provenance",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| Repository | `{meta.repo_id}` |",
        f"| Experiment | `{meta.experiment_short_code}` |",
        f"| Run ID | `{meta.run_id}` |",
        f"| Base Git SHA | `{meta.base_git_sha}` |",
        f"| Eval Suite | `{meta.eval_suite_id}` |",
        f"| Dataset Snapshot | `{dataset_str}` |",
        f"| Environment Fingerprint | `{env_hash_str}` |",
        "",
        "## Evaluation Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| BPB | `{meta.bpb:.6f}` |",
        f"| M_FLOP | `{meta.m_flop:.4f}` |",
        f"| M_wallclock | `{wallclock_str}` |",
        "",
    ]
    return "\n".join([*frontmatter_lines, *body_lines])


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _split_hf_repo_id(repo_id: str) -> tuple[str | None, str]:
    cleaned = repo_id.strip().strip("/")
    if not cleaned:
        raise ValueError("repo_id must not be empty")
    if "/" not in cleaned:
        return None, cleaned
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Expected Hugging Face repo_id 'org/name' or 'name', got {repo_id!r}")
    return parts[0], parts[1]


class HFArtifactPublisher:
    """Builds SHA-256-verified publish plans and uploads artifacts to Hugging Face Hub."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = "https://huggingface.co",
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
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
    ) -> HFArtifactPublisher:
        """Construct a publisher from `ReishiConfig` (env, local store, or HF CLI token)."""
        return cls(
            token=cfg.resolve_secret(cfg.huggingface.token_env),
            client=client,
            transport=transport,
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def build_publish_plan(
        self,
        repo_id: str,
        local_files: Sequence[Path],
        *,
        card_meta: HFModelCardMetadata,
        repo_type: HFRepoType = "model",
        private: bool = True,
    ) -> HFPublishPlan:
        """Validate local files, compute SHA-256 digests, and render the model card."""
        _split_hf_repo_id(repo_id)
        cleaned_repo_id = repo_id.strip().strip("/")
        files: list[dict[str, Any]] = []
        seen_names: set[str] = {"README.md"}
        total_bytes = 0

        for file_path in local_files:
            resolved = file_path.expanduser().resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Artifact file does not exist: {resolved}")
            if not resolved.is_file():
                raise ValueError(f"Artifact path is not a regular file: {resolved}")
            path_in_repo = resolved.name
            if path_in_repo in seen_names:
                raise ValueError(f"Duplicate or reserved path_in_repo: {path_in_repo!r}")
            seen_names.add(path_in_repo)

            sha256_hex, size_bytes = _sha256_file(resolved)
            total_bytes += size_bytes
            files.append(
                {
                    "path_in_repo": path_in_repo,
                    "local_path": str(resolved),
                    "size_bytes": size_bytes,
                    "sha256": sha256_hex,
                }
            )

        card_markdown = render_model_card(card_meta)
        total_bytes += len(card_markdown.encode("utf-8"))

        return HFPublishPlan(
            repo_id=cleaned_repo_id,
            repo_type=repo_type,
            private=private,
            files=files,
            model_card_markdown=card_markdown,
            total_bytes=total_bytes,
        )

    def _validate_plan(self, plan: HFPublishPlan) -> dict[str, str]:
        card_bytes = plan.model_card_markdown.encode("utf-8")
        sha256_by_file: dict[str, str] = {
            "README.md": hashlib.sha256(card_bytes).hexdigest()
        }
        seen: set[str] = {"README.md"}

        for entry in plan.files:
            path_in_repo = str(entry.get("path_in_repo") or "").strip()
            expected_sha = str(entry.get("sha256") or "").strip()
            local_path_raw = entry.get("local_path")
            if not path_in_repo or not expected_sha:
                raise ValueError("Publish plan file entry missing 'path_in_repo' or 'sha256'")
            if path_in_repo in seen:
                raise ValueError(f"Duplicate file entry in publish plan: {path_in_repo!r}")
            seen.add(path_in_repo)

            if isinstance(local_path_raw, str) and local_path_raw:
                local_path = Path(local_path_raw)
                if not local_path.is_file():
                    raise FileNotFoundError(f"Planned artifact file missing: {local_path}")
                actual_sha, _ = _sha256_file(local_path)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"SHA-256 mismatch for '{path_in_repo}': "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            sha256_by_file[path_in_repo] = expected_sha

        return sha256_by_file

    def publish(self, plan: HFPublishPlan, *, dry_run: bool = True) -> HFPublishReceipt:
        """Execute (or dry-run validate) a publish plan against Hugging Face Hub."""
        sha256_by_file = self._validate_plan(plan)
        uploaded_files = sorted(sha256_by_file.keys())

        if dry_run:
            return HFPublishReceipt(
                repo_id=plan.repo_id,
                repo_type=plan.repo_type,
                dry_run=True,
                created_repo=False,
                uploaded_files=uploaded_files,
                commit_url=None,
                sha256_by_file=sha256_by_file,
            )

        if not self._token:
            raise ValueError("A non-empty Hugging Face token is required for live publish")

        org, repo_name = _split_hf_repo_id(plan.repo_id)
        create_payload: dict[str, Any] = {
            "type": plan.repo_type,
            "name": repo_name,
            "private": plan.private,
        }
        if org:
            create_payload["organization"] = org

        try:
            create_resp = self._client.post(
                f"{self.base_url}/api/repos/create",
                json=create_payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise HuggingFaceConnectorError(
                f"Failed to create Hugging Face repo '{plan.repo_id}': {exc}"
            ) from exc

        if create_resp.status_code == 409:
            created_repo = False
        elif create_resp.status_code >= 400:
            raise HuggingFaceConnectorError(
                f"Hugging Face repo create returned HTTP {create_resp.status_code}: "
                f"{create_resp.text[:200]}"
            )
        else:
            created_repo = True

        operations: list[dict[str, Any]] = [
            {
                "key": "file",
                "value": {
                    "path": "README.md",
                    "encoding": "base64",
                    "content": base64.b64encode(
                        plan.model_card_markdown.encode("utf-8")
                    ).decode("ascii"),
                },
            }
        ]
        for entry in plan.files:
            path_in_repo = str(entry["path_in_repo"])
            local_path = Path(str(entry["local_path"]))
            encoded = base64.b64encode(local_path.read_bytes()).decode("ascii")
            operations.append(
                {
                    "key": "file",
                    "value": {
                        "path": path_in_repo,
                        "encoding": "base64",
                        "content": encoded,
                    },
                }
            )

        commit_payload: dict[str, Any] = {
            "summary": f"Publish {plan.repo_id} via ReiShI",
            "operations": operations,
        }
        commit_endpoint = f"/api/{plan.repo_type}s/{plan.repo_id}/commit/main"
        try:
            commit_resp = self._client.post(
                f"{self.base_url}{commit_endpoint}",
                json=commit_payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise HuggingFaceConnectorError(
                f"Failed to commit artifacts to '{plan.repo_id}': {exc}"
            ) from exc

        if commit_resp.status_code >= 400:
            raise HuggingFaceConnectorError(
                f"Hugging Face commit returned HTTP {commit_resp.status_code}: "
                f"{commit_resp.text[:200]}"
            )

        commit_url: str | None = None
        try:
            commit_data = commit_resp.json()
        except ValueError:
            commit_data = None
        if isinstance(commit_data, dict):
            raw_url = commit_data.get("commitUrl") or commit_data.get("commit_url")
            if isinstance(raw_url, str) and raw_url.strip():
                commit_url = raw_url.strip()

        return HFPublishReceipt(
            repo_id=plan.repo_id,
            repo_type=plan.repo_type,
            dry_run=False,
            created_repo=created_repo,
            uploaded_files=uploaded_files,
            commit_url=commit_url,
            sha256_by_file=sha256_by_file,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> HFArtifactPublisher:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
