"""GitHub automation connector for graduation PRs, check status, and release feeds."""

from __future__ import annotations

from datetime import UTC, datetime
from types import TracebackType
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig


class GitHubConnectorError(RuntimeError):
    """Raised when a GitHub API request fails or returns malformed data."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GitHubBranchRef(_StrictModel):
    repo: str
    branch: str
    sha: str


class GitHubPullRequest(_StrictModel):
    repo: str
    number: int
    title: str
    html_url: str
    head_branch: str
    base_branch: str
    state: str


class GitHubCheckSummary(_StrictModel):
    repo: str
    ref: str
    total_checks: int
    passed: int
    failed: int
    pending: int
    all_passed: bool
    failed_names: list[str] = Field(default_factory=list)


class GitHubReleaseRecord(_StrictModel):
    repo: str
    tag_name: str
    name: str
    html_url: str
    body: str
    published_at: datetime | None = None


class GitHubCommitRecord(_StrictModel):
    repo: str
    sha: str
    message: str
    author: str
    html_url: str
    committed_at: datetime | None = None


def _split_repo(repo: str) -> tuple[str, str]:
    cleaned = repo.strip().strip("/")
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Expected GitHub repository in 'owner/name' format, got {repo!r}")
    return parts[0], parts[1]


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


_PASSED_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})


class GitHubConnector:
    """HTTP client for GitHub branches, graduation PRs, CI check runs, releases, and commits."""

    def __init__(
        self,
        token: str | None = None,
        *,
        api_base_url: str = "https://api.github.com",
        default_repo: str = "osailabs/model1-recipe",
        timeout_sec: float = 30.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        _split_repo(default_repo)
        self.api_base_url = api_base_url.rstrip("/")
        self.default_repo = default_repo.strip().strip("/")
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
    ) -> GitHubConnector:
        """Construct a connector from `ReishiConfig` (env, local store, or `gh auth token`)."""
        return cls(
            token=cfg.resolve_secret(cfg.github.token_env),
            default_repo=cfg.github.target_recipe_repo,
            client=client,
            transport=transport,
        )

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _resolve_repo(self, repo: str | None) -> tuple[str, str, str]:
        target = (repo or self.default_repo).strip().strip("/")
        owner, name = _split_repo(target)
        return target, owner, name

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.api_base_url}{path}"
        try:
            response = self._client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise GitHubConnectorError(f"GitHub {method} {path} failed: {exc}") from exc

        if response.status_code >= 400:
            raise GitHubConnectorError(
                f"GitHub {method} {path} returned HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise GitHubConnectorError(
                f"GitHub {method} {path} returned invalid JSON: {exc}"
            ) from exc

    def get_branch_sha(self, branch: str, *, repo: str | None = None) -> GitHubBranchRef:
        """Return the commit SHA pointed to by `branch`."""
        cleaned_branch = branch.strip().removeprefix("refs/heads/")
        if not cleaned_branch:
            raise ValueError("branch must not be empty")
        target, owner, name = self._resolve_repo(repo)
        encoded_branch = quote(cleaned_branch, safe="/")
        payload = self._request_json(
            "GET",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/git/ref/heads/{encoded_branch}",
        )
        if not isinstance(payload, dict):
            raise GitHubConnectorError("Expected JSON object for branch ref")
        obj = payload.get("object")
        sha = obj.get("sha") if isinstance(obj, dict) else None
        if not isinstance(sha, str) or not sha.strip():
            raise GitHubConnectorError(f"Branch ref '{cleaned_branch}' missing object.sha")
        return GitHubBranchRef(repo=target, branch=cleaned_branch, sha=sha.strip())

    def create_branch(
        self,
        new_branch: str,
        from_sha: str,
        *,
        repo: str | None = None,
    ) -> GitHubBranchRef:
        """Create a new branch ref pointing at `from_sha`."""
        cleaned_branch = new_branch.strip().removeprefix("refs/heads/")
        cleaned_sha = from_sha.strip()
        if not cleaned_branch:
            raise ValueError("new_branch must not be empty")
        if not cleaned_sha:
            raise ValueError("from_sha must not be empty")
        target, owner, name = self._resolve_repo(repo)
        payload = self._request_json(
            "POST",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/git/refs",
            json_body={"ref": f"refs/heads/{cleaned_branch}", "sha": cleaned_sha},
        )
        if not isinstance(payload, dict):
            raise GitHubConnectorError("Expected JSON object when creating branch ref")
        obj = payload.get("object")
        sha = obj.get("sha") if isinstance(obj, dict) else None
        if not isinstance(sha, str) or not sha.strip():
            sha = cleaned_sha
        return GitHubBranchRef(repo=target, branch=cleaned_branch, sha=sha.strip())

    @staticmethod
    def format_graduation_pr_body(
        *,
        experiment_short_code: str,
        run_id: str,
        axis: str,
        m_flop: float,
        m_wallclock: float,
        bpb: float,
        summary: str,
        skeptic_summary: str | None = None,
    ) -> str:
        """Format a structured Markdown pull-request description for frontier graduation."""
        lines = [
            f"## Frontier Graduation: `{experiment_short_code}`",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| Experiment | `{experiment_short_code}` |",
            f"| Run ID | `{run_id}` |",
            f"| Axis | `{axis}` |",
            f"| BPB | `{bpb:.6f}` |",
            f"| M_FLOP | `{m_flop:.4f}` |",
            f"| M_wallclock | `{m_wallclock:.4f}` |",
            "",
            "### Summary",
            summary.strip(),
        ]
        if skeptic_summary and skeptic_summary.strip():
            lines.extend(["", "### Adversarial Skeptic Review", skeptic_summary.strip()])
        return "\n".join(lines) + "\n"

    def open_graduation_pr(
        self,
        *,
        title: str,
        head_branch: str,
        base_branch: str = "main",
        body: str,
        draft: bool = False,
        repo: str | None = None,
    ) -> GitHubPullRequest:
        """Open a graduation pull request from `head_branch` into `base_branch`."""
        target, owner, name = self._resolve_repo(repo)
        payload = self._request_json(
            "POST",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/pulls",
            json_body={
                "title": title,
                "head": head_branch,
                "base": base_branch,
                "body": body,
                "draft": draft,
            },
        )
        if not isinstance(payload, dict):
            raise GitHubConnectorError("Expected JSON object when opening pull request")
        number = payload.get("number")
        html_url = payload.get("html_url")
        state = payload.get("state")
        if not isinstance(number, int) or isinstance(number, bool):
            raise GitHubConnectorError("Pull request response missing integer 'number'")
        if not isinstance(html_url, str) or not html_url.strip():
            raise GitHubConnectorError("Pull request response missing 'html_url'")
        return GitHubPullRequest(
            repo=target,
            number=number,
            title=str(payload.get("title") or title),
            html_url=html_url,
            head_branch=head_branch,
            base_branch=base_branch,
            state=str(state or "open"),
        )

    def get_commit_checks(self, ref: str, *, repo: str | None = None) -> GitHubCheckSummary:
        """Query GitHub check runs for `ref` and summarize pass/fail/pending counts."""
        cleaned_ref = ref.strip()
        if not cleaned_ref:
            raise ValueError("ref must not be empty")
        target, owner, name = self._resolve_repo(repo)
        payload = self._request_json(
            "GET",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/commits/{quote(cleaned_ref, safe='')}/check-runs",
        )
        if not isinstance(payload, dict):
            raise GitHubConnectorError("Expected JSON object for check-runs response")
        check_runs = payload.get("check_runs")
        if not isinstance(check_runs, list):
            raise GitHubConnectorError("check-runs response missing 'check_runs' list")

        passed = 0
        failed = 0
        pending = 0
        failed_names: list[str] = []

        for idx, run in enumerate(check_runs):
            if not isinstance(run, dict):
                raise GitHubConnectorError(f"check_runs[{idx}] is not an object")
            run_name = str(run.get("name") or f"check-{idx}")
            status = str(run.get("status") or "").lower()
            conclusion = str(run.get("conclusion") or "").lower()
            if status != "completed":
                pending += 1
            elif conclusion in _PASSED_CONCLUSIONS:
                passed += 1
            else:
                failed += 1
                failed_names.append(run_name)

        total = len(check_runs)
        all_passed = total > 0 and failed == 0 and pending == 0
        return GitHubCheckSummary(
            repo=target,
            ref=cleaned_ref,
            total_checks=total,
            passed=passed,
            failed=failed,
            pending=pending,
            all_passed=all_passed,
            failed_names=failed_names,
        )

    def list_releases(self, repo: str, *, limit: int = 10) -> list[GitHubReleaseRecord]:
        """List recent releases for `repo` (for external literature/kernel feeds)."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        target, owner, name = self._resolve_repo(repo)
        payload = self._request_json(
            "GET",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/releases",
            params={"per_page": limit},
        )
        if not isinstance(payload, list):
            raise GitHubConnectorError("Expected JSON list for releases response")

        records: list[GitHubReleaseRecord] = []
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise GitHubConnectorError(f"releases[{idx}] is not an object")
            tag = str(item.get("tag_name") or "").strip()
            html_url = str(item.get("html_url") or "").strip()
            if not tag or not html_url:
                raise GitHubConnectorError(f"releases[{idx}] missing tag_name or html_url")
            records.append(
                GitHubReleaseRecord(
                    repo=target,
                    tag_name=tag,
                    name=str(item.get("name") or tag),
                    html_url=html_url,
                    body=str(item.get("body") or ""),
                    published_at=_parse_iso_datetime(item.get("published_at")),
                )
            )
        return records

    def list_commits(
        self,
        repo: str,
        *,
        branch: str | None = None,
        limit: int = 10,
    ) -> list[GitHubCommitRecord]:
        """List recent commits for `repo`, optionally filtered to `branch`."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        target, owner, name = self._resolve_repo(repo)
        params: dict[str, Any] = {"per_page": limit}
        if branch and branch.strip():
            params["sha"] = branch.strip()
        payload = self._request_json(
            "GET",
            f"/repos/{quote(owner, safe='')}/{quote(name, safe='')}/commits",
            params=params,
        )
        if not isinstance(payload, list):
            raise GitHubConnectorError("Expected JSON list for commits response")

        records: list[GitHubCommitRecord] = []
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise GitHubConnectorError(f"commits[{idx}] is not an object")
            sha = str(item.get("sha") or "").strip()
            html_url = str(item.get("html_url") or "").strip()
            commit_obj = item.get("commit")
            if not sha or not html_url or not isinstance(commit_obj, dict):
                raise GitHubConnectorError(f"commits[{idx}] missing sha, html_url, or commit object")
            author_obj = commit_obj.get("author")
            author_name = (
                str(author_obj.get("name") or "")
                if isinstance(author_obj, dict)
                else ""
            )
            if not author_name:
                gh_author = item.get("author")
                if isinstance(gh_author, dict):
                    author_name = str(gh_author.get("login") or "")
            records.append(
                GitHubCommitRecord(
                    repo=target,
                    sha=sha,
                    message=str(commit_obj.get("message") or ""),
                    author=author_name or "unknown",
                    html_url=html_url,
                    committed_at=(
                        _parse_iso_datetime(author_obj.get("date"))
                        if isinstance(author_obj, dict)
                        else None
                    ),
                )
            )
        return records

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> GitHubConnector:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
