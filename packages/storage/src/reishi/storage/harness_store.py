"""Versioned, S3-mirrored Zone-B Self-Improving Harness Store (`h0 -> k1 -> k2...`).

Implements RAS-inspired recursive harness evolution storage strictly inside Zone B:
- Structured diffable harness files (`prompts/`, `guardrails.md`, `memory.md`,
  `modeling.md`, `skills/*/SKILL.md`, `scripts/*.py`)
- Scoped editor ownership maps with automatic revert of out-of-scope edits
- Mandatory machine-checked `ChangeManifest` (`CHANGE.json`) with expected gate moves
- Full `branches/` history (`harness.diff`, `CHANGE.json`, `RATIONALE.md`, `decision.json`)
- Canonical content-digest deduplication (prevents p-hacking identical harness retries)
- Atomic promotion (`k{N}`), instant rollback, and `protocol.json` campaign freezing
"""

from __future__ import annotations

import contextlib
import difflib
import fnmatch
import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import StorageMode
from reishi.common.paths import atomic_write_text, resolve_path
from reishi.common.provenance import compute_sha256_hex
from reishi.storage.artifacts import ArtifactStore, RetentionPolicy, create_artifact_store

HARNESS_SCHEMA_VERSION = "reishi.harness.v1"
HARNESS_REL_DIR = "data/harness"
HARNESS_ARTIFACT_PREFIX = "harness"

HarnessScope = Literal["planning", "integrity", "modeling", "literature", "all"]
GateDirection = Literal["raise", "keep", "lower"]
HarnessVersionStatus = Literal["active", "superseded", "rolled_back"]
BranchDecision = Literal["pending", "accepted", "rejected", "grafted", "rolled_back"]

HARNESS_EDITOR_SCOPES: dict[HarnessScope, tuple[str, ...]] = {
    "planning": (
        "prompts/*.md",
        "memory.md",
        "skills/*.md",
        "skills/*/SKILL.md",
    ),
    "integrity": (
        "guardrails.md",
        "skills/anomaly_diagnosis/*",
        "skills/prior_art_discipline/*",
    ),
    "modeling": (
        "modeling.md",
        "scripts/*.py",
    ),
    "literature": (
        "memory.md",
        "scripts/*.py",
        "skills/*.md",
        "skills/*/SKILL.md",
    ),
    "all": ("*", "**/*"),
}

DEFAULT_HARNESS_FILES: dict[str, str] = {
    "prompts/system_prompt.md": (
        "# ReiShI Autonomous Pretraining Operator (h0)\n\n"
        "You are operating ReiShI to maximize verified compute efficiency (M_FLOP, M_wallclock)\n"
        "on the uncheatable frontier without regressing transfer domains or epistemic integrity.\n\n"
        "## Core Loop\n"
        "1. Always inspect `get_research_context` before proposing work.\n"
        "2. Run `check_idea_prior_art` and `search_incidents` before queueing or launching.\n"
        "3. Record quantitative predictions (`m_flop`, `m_wallclock`) before executing runs.\n"
        "4. Never treat continued-pretraining (CPT) runs as from-scratch Pareto anchors.\n"
    ),
    "prompts/tool_guidance.md": (
        "# Progressive-Disclosure MCP Guidance\n\n"
        "- Start at Layer 0 (`get_research_context`) and drill down only into the binding bottleneck.\n"
        "- Verify reported metrics with `get_run_evidence` before citing or promoting any run.\n"
        "- Use `search_arxiv_papers` and `recommend_from_literature` when a thread saturates.\n"
        "- Keep every Zone-B harness edit minimal, reversible, and backed by `CHANGE.json`.\n"
    ),
    "guardrails.md": (
        "# Epistemic & Operational Guardrails\n\n"
        "- Never hardcode run IDs, experiment IDs, or memorized numeric tables inside heuristics.\n"
        "- Never reference or probe isolated holdout evaluation tables or credentials.\n"
        "- Block promotion whenever critical integrity findings remain open or reliable gates regress.\n"
        "- Distinguish exploratory runs from matched-budget confirmatory runs.\n"
    ),
    "memory.md": (
        "# Distilled Cross-Session Research Memory\n\n"
        "<!-- reishi:placeholder distilled_lessons -->\n"
        "- Check headroom attribution first: prioritize the highest-headroom bottleneck axis.\n"
        "- Avoid repeating refuted hyperparameter/architecture configs without a new causal fix.\n"
    ),
    "modeling.md": (
        "# Surrogate, Scaling & Sweep Guidance\n\n"
        "- Prefer log-FLOP space power-law fits with bootstrap CIs over point estimates.\n"
        "- Require > 1 SE improvement over pooled run-to-run variance before promoting harness edits.\n"
        "- Pair candidate evaluations on identical historical trajectories to cancel variance.\n"
    ),
    "skills/prior_art_discipline/SKILL.md": (
        "# Prior-Art & Novelty Discipline\n\n"
        "1. Query both semantic archive similarity and negative/refuted experiments.\n"
        "2. Reject duplicate ideas unless the causal mechanism or substrate changed materially.\n"
        "3. Link every follow-up experiment to its `parent_experiment_id`.\n"
    ),
    "skills/anomaly_diagnosis/SKILL.md": (
        "# Anomaly & Integrity Diagnosis Playbook\n\n"
        "1. On loss spike or NaN, inspect `inspect_anomaly` and bad-batch forensics first.\n"
        "2. Check precision SQNR/underflow and gradient norm explosion before changing architecture.\n"
        "3. Log reusable root-cause fixes into the Incident Knowledge Base.\n"
    ),
    "scripts/idea_ranker.py": (
        '"""Default pure-Python Zone-B candidate idea / experiment ranker (h0).\n\n'
        "Must be purely feature-driven (no ID memorization, no I/O, no network).\n"
        '"""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n\n"
        "def score_candidates(\n"
        "    items: list[dict[str, Any]],\n"
        "    context: dict[str, Any] | None = None,\n"
        ") -> list[float]:\n"
        '    """Score candidate actions/ideas using generic normalized feature signals."""\n'
        "    ctx = context or {}\n"
        "    headroom_bonus = float(ctx.get('headroom_weight', 0.35))\n"
        "    scores: list[float] = []\n"
        "    for item in items:\n"
        "        predicted_gain = float(item.get('predicted_gain', 0.0) or 0.0)\n"
        "        novelty = float(item.get('novelty_score', 0.5) or 0.5)\n"
        "        headroom = float(item.get('headroom_score', 0.5) or 0.5)\n"
        "        risk = float(item.get('risk_penalty', 0.0) or 0.0)\n"
        "        score = (\n"
        "            0.45 * predicted_gain\n"
        "            + 0.25 * novelty\n"
        "            + headroom_bonus * headroom\n"
        "            - 0.30 * risk\n"
        "        )\n"
        "        scores.append(float(score))\n"
        "    return scores\n"
    ),
}

_VERSION_NUM_RE = re.compile(r"^k(\d+)$")
_EVIDENCE_REF_RE = re.compile(
    r"(exp[-_]?\d+|run[-_a-z0-9]+|br_[a-f0-9]+|inc[-_]?\d+|fnd[-_a-z0-9]+|"
    r"arxiv:\d{4}\.\d{4,5}|h0\b|k\d+\b|bootstrap|headroom|integrity|trace|replay)",
    re.IGNORECASE,
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GateExpectation(_StrictModel):
    """Predicted directional effect of a Zone-B harness edit on a single gate."""

    direction: GateDirection
    size: str = Field(min_length=1, max_length=120)
    why: str = Field(min_length=3, max_length=600)


class ChangeManifest(_StrictModel):
    """Mandatory machine-checked `CHANGE.json` committed before evaluating a harness edit."""

    mechanism: str = Field(min_length=8, max_length=1200)
    change: str = Field(min_length=5, max_length=1200)
    components: list[str] = Field(min_length=1)
    expected: dict[str, GateExpectation] = Field(min_length=1)


class GateCreditOutcome(_StrictModel):
    """Predicted-vs-observed credit assignment outcome for one gate."""

    gate: str = Field(min_length=1)
    expected_direction: GateDirection
    expected_size: str = ""
    baseline_value: float | None = None
    candidate_value: float | None = None
    observed_delta: float | None = None
    pooled_se: float | None = None
    matched: bool | None = None
    note: str = ""


class HarnessVersionRecord(_StrictModel):
    """Immutable snapshot of an active or historical Zone-B harness version."""

    schema_version: str = HARNESS_SCHEMA_VERSION
    version_id: str = Field(min_length=1)
    parent_version_id: str | None = None
    digest: str = Field(min_length=16)
    scope: HarnessScope = "all"
    status: HarnessVersionStatus = "active"
    source_branch_id: str | None = None
    operator_version_id: str | None = None
    files: dict[str, str] = Field(default_factory=dict)
    created_by: str = "system"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class HarnessBranchRecord(_StrictModel):
    """Auditable branch record for every attempted Zone-B edit (accepted, rejected, or grafted)."""

    schema_version: str = HARNESS_SCHEMA_VERSION
    branch_id: str = Field(min_length=1)
    parent_version_id: str = Field(min_length=1)
    parent_digest: str = Field(min_length=16)
    candidate_digest: str = Field(min_length=16)
    scope: HarnessScope
    changed_files: list[str] = Field(default_factory=list)
    reverted_out_of_scope_files: list[str] = Field(default_factory=list)
    candidate_files: dict[str, str] = Field(default_factory=dict)
    unified_diff: str = ""
    change_manifest: ChangeManifest
    guard_report: dict[str, Any] | None = None
    shuffled_audit: dict[str, Any] | None = None
    replay_report: dict[str, Any] | None = None
    credit_assignment: list[GateCreditOutcome] = Field(default_factory=list)
    credit_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    decision: BranchDecision = "pending"
    decision_reason: str = ""
    is_duplicate_digest: bool = False
    duplicate_of_branch_id: str | None = None
    grafted_from_branches: list[str] = Field(default_factory=list)
    promoted_version_id: str | None = None
    created_by: str = "agent"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    decided_at: str | None = None


class ProtocolFreezeRecord(_StrictModel):
    """Frozen SHA-256 campaign protocol snapshot (`protocol.json`) preventing silent drift."""

    schema_version: str = HARNESS_SCHEMA_VERSION
    campaign_id: str = Field(min_length=1)
    protocol_digest: str = Field(min_length=16)
    harness_version_id: str = Field(min_length=1)
    harness_digest: str = Field(min_length=16)
    config_digest: str = Field(min_length=16)
    component_digests: dict[str, str] = Field(default_factory=dict)
    notes: str = ""
    created_by: str = "operator"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ProtocolVerificationResult(_StrictModel):
    """Result of verifying live state against a frozen campaign `protocol.json`."""

    campaign_id: str
    exists: bool
    matched: bool
    allow_protocol_change: bool = False
    expected_protocol_digest: str | None = None
    current_protocol_digest: str | None = None
    drifted_components: list[str] = Field(default_factory=list)
    detail: str


def normalize_harness_relpath(raw_path: str) -> str:
    """Validate and normalize a relative POSIX path inside the Zone-B harness tree."""
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        raise ValueError("Harness file path must not be empty.")
    if "\x00" in cleaned:
        raise ValueError(f"Harness file path contains null byte: {raw_path!r}")
    if cleaned.startswith("/") or ":" in cleaned.split("/", 1)[0]:
        raise ValueError(f"Harness file path must be relative, got: {raw_path!r}")
    parts = [part for part in cleaned.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Harness file path escapes Zone-B root: {raw_path!r}")
    return "/".join(parts)


def path_in_harness_scope(rel_path: str, scope: HarnessScope) -> bool:
    """Return True iff `rel_path` is editable under the given scoped editor role."""
    norm = normalize_harness_relpath(rel_path)
    if scope == "all":
        return True
    patterns = HARNESS_EDITOR_SCOPES[scope]
    return any(fnmatch.fnmatch(norm, pattern) for pattern in patterns)


def compute_harness_digest(files: Mapping[str, str]) -> str:
    """Compute canonical SHA-256 digest over sorted `(rel_path, content_sha256)` pairs."""
    lines: list[str] = []
    for rel_path in sorted(files.keys()):
        norm = normalize_harness_relpath(rel_path)
        content_hash = compute_sha256_hex(files[rel_path])
        lines.append(f"{norm}\0{content_hash}")
    return compute_sha256_hex("\n".join(lines))


def compute_unified_harness_diff(
    parent_files: Mapping[str, str],
    candidate_files: Mapping[str, str],
) -> tuple[list[str], str]:
    """Compute sorted changed paths and standard unified diff across two harness snapshots."""
    all_paths = sorted(set(parent_files.keys()) | set(candidate_files.keys()))
    changed: list[str] = []
    diff_chunks: list[str] = []
    for rel_path in all_paths:
        old_text = parent_files.get(rel_path)
        new_text = candidate_files.get(rel_path)
        if old_text == new_text:
            continue
        changed.append(rel_path)
        old_lines = (old_text or "").splitlines(keepends=True)
        new_lines = (new_text or "").splitlines(keepends=True)
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=3,
            )
        )
        diff_chunks.append("".join(diff_lines))
    return changed, "\n".join(chunk for chunk in diff_chunks if chunk).strip()


def validate_change_manifest(
    manifest: ChangeManifest,
    changed_files: Sequence[str],
    *,
    require_evidence_reference: bool = True,
) -> list[str]:
    """Return actionable validation errors for a `CHANGE.json` manifest (RAS `change_problems`)."""
    problems: list[str] = []
    if require_evidence_reference and not _EVIDENCE_REF_RE.search(manifest.mechanism):
        problems.append(
            "CHANGE.json `mechanism` must cite a concrete observed evidence reference "
            "(e.g., run ID, experiment code, branch ID, finding ID, integrity/headroom signal, or 'bootstrap')."
        )
    norm_declared = {normalize_harness_relpath(p) for p in manifest.components}
    norm_changed = {normalize_harness_relpath(p) for p in changed_files}
    if not norm_changed:
        problems.append("Candidate edit produced zero effective file changes inside allowed scope.")
    else:
        undeclared = sorted(norm_changed - norm_declared)
        if undeclared:
            problems.append(
                f"CHANGE.json `components` omits modified file(s): {', '.join(undeclared)}."
            )
    if not manifest.expected:
        problems.append("CHANGE.json `expected` must predict at least one gate outcome.")
    return problems


class ZoneBHarnessStore:
    """Thread-safe local + S3-mirrored store for Zone-B harness versions, branches & protocols."""

    def __init__(
        self,
        cfg: ReishiConfig | None = None,
        *,
        base_dir: Path | None = None,
        store_dir: Path | None = None,
        artifact_store: ArtifactStore | None = None,
        sync_to_artifact_store: bool = True,
    ) -> None:
        self._cfg = cfg
        self._base_dir = base_dir
        self._sync_enabled = sync_to_artifact_store

        if store_dir is not None:
            self._store_dir = store_dir.resolve()
        elif cfg is not None:
            self._store_dir = resolve_path(HARNESS_REL_DIR, base_dir)
        else:
            root = base_dir if base_dir is not None else Path.cwd()
            self._store_dir = (root / HARNESS_REL_DIR).resolve()

        self._artifact_store = artifact_store
        if (
            self._artifact_store is None
            and sync_to_artifact_store
            and cfg is not None
            and cfg.profile.mode == StorageMode.REMOTE
        ):
            with contextlib.suppress(Exception):
                self._artifact_store = create_artifact_store(cfg, base_dir=base_dir)

        self._lock = threading.Lock()
        self._hydrated_remote = False

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def active_dir(self) -> Path:
        return self._store_dir / "active"

    @property
    def branches_dir(self) -> Path:
        return self._store_dir / "branches"

    @property
    def protocols_dir(self) -> Path:
        return self._store_dir / "protocols"

    @property
    def versions_path(self) -> Path:
        return self._store_dir / "versions.jsonl"

    @property
    def branches_path(self) -> Path:
        return self._store_dir / "branches.jsonl"

    @property
    def protocols_path(self) -> Path:
        return self._store_dir / "protocols.jsonl"

    def _hydrate_from_remote_once(self) -> None:
        if self._hydrated_remote or self._artifact_store is None:
            return
        self._hydrated_remote = True
        for filename in ("versions.jsonl", "branches.jsonl", "protocols.jsonl"):
            local_file = self._store_dir / filename
            if local_file.exists():
                continue
            key = f"{HARNESS_ARTIFACT_PREFIX}/{filename}"
            with contextlib.suppress(Exception):
                raw = self._artifact_store.get_bytes(key)
                if raw:
                    atomic_write_text(local_file, raw.decode("utf-8"))

    def _sync_file_to_remote(self, local_path: Path, filename: str) -> None:
        if not self._sync_enabled or self._artifact_store is None:
            return
        if not local_path.exists():
            return
        key = f"{HARNESS_ARTIFACT_PREFIX}/{filename}"
        with contextlib.suppress(Exception):
            self._artifact_store.put_bytes(
                key,
                local_path.read_bytes(),
                retention_policy=RetentionPolicy.MILESTONE,
            )

    def _read_jsonl_models(self, path: Path, cls: type[BaseModel]) -> list[Any]:
        if not path.exists():
            return []
        items: list[Any] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            with contextlib.suppress(Exception):
                items.append(cls.model_validate(json.loads(line)))
        return items

    def _write_jsonl_models(self, path: Path, filename: str, items: Sequence[BaseModel]) -> None:
        text = "\n".join(
            json.dumps(item.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
            for item in items
        )
        if text:
            text += "\n"
        atomic_write_text(path, text)
        self._sync_file_to_remote(path, filename)

    def _materialize_active_tree(self, files: Mapping[str, str]) -> None:
        """Write active harness files cleanly into `data/harness/active/`."""
        self.active_dir.mkdir(parents=True, exist_ok=True)
        desired = {normalize_harness_relpath(k): v for k, v in files.items()}
        # Remove stale files no longer in the active harness snapshot
        for existing in list(self.active_dir.rglob("*")):
            if existing.is_file():
                rel = existing.relative_to(self.active_dir).as_posix()
                if rel not in desired:
                    with contextlib.suppress(OSError):
                        existing.unlink()
        for rel_path, content in desired.items():
            atomic_write_text(self.active_dir / rel_path, content)

    def _write_branch_artifacts(self, branch: HarnessBranchRecord) -> None:
        bdir = self.branches_dir / branch.branch_id
        bdir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            bdir / "CHANGE.json",
            json.dumps(branch.change_manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        )
        atomic_write_text(bdir / "harness.diff", (branch.unified_diff or "") + "\n")
        rationale_lines = [
            f"# Branch `{branch.branch_id}` ({branch.scope})",
            "",
            f"- Parent: `{branch.parent_version_id}` (`{branch.parent_digest[:12]}`)",
            f"- Candidate digest: `{branch.candidate_digest[:12]}`",
            f"- Decision: `{branch.decision}`",
            f"- Reason: {branch.decision_reason or 'Pending replay/promotion'}",
            "",
            "## Mechanism",
            branch.change_manifest.mechanism,
            "",
            "## Change",
            branch.change_manifest.change,
        ]
        atomic_write_text(bdir / "RATIONALE.md", "\n".join(rationale_lines) + "\n")
        decision_payload = {
            "branch_id": branch.branch_id,
            "decision": branch.decision,
            "decision_reason": branch.decision_reason,
            "is_duplicate_digest": branch.is_duplicate_digest,
            "duplicate_of_branch_id": branch.duplicate_of_branch_id,
            "promoted_version_id": branch.promoted_version_id,
            "credit_accuracy": branch.credit_accuracy,
            "credit_assignment": [c.model_dump(mode="json") for c in branch.credit_assignment],
            "decided_at": branch.decided_at,
        }
        atomic_write_text(
            bdir / "decision.json",
            json.dumps(decision_payload, indent=2, sort_keys=True) + "\n",
        )
        if branch.guard_report and branch.guard_report.get("guard_markdown"):
            atomic_write_text(bdir / "GUARD.md", str(branch.guard_report["guard_markdown"]))

    def ensure_initialized(self) -> HarnessVersionRecord:
        """Bootstrap `h0` if no harness versions exist yet and return the active version."""
        with self._lock:
            return self._ensure_initialized_locked()

    def _ensure_initialized_locked(self) -> HarnessVersionRecord:
        self._hydrate_from_remote_once()
        versions: list[HarnessVersionRecord] = self._read_jsonl_models(
            self.versions_path, HarnessVersionRecord
        )
        if versions:
            active = next((v for v in reversed(versions) if v.status == "active"), versions[-1])
            if not self.active_dir.exists():
                self._materialize_active_tree(active.files)
            return active

        files = {normalize_harness_relpath(k): v for k, v in DEFAULT_HARNESS_FILES.items()}
        h0 = HarnessVersionRecord(
            version_id="h0",
            parent_version_id=None,
            digest=compute_harness_digest(files),
            scope="all",
            status="active",
            files=files,
            created_by="system",
        )
        self._write_jsonl_models(self.versions_path, "versions.jsonl", [h0])
        self._materialize_active_tree(h0.files)
        return h0

    def get_active_version(self) -> HarnessVersionRecord:
        return self.ensure_initialized()

    def list_versions(self) -> list[HarnessVersionRecord]:
        with self._lock:
            self._ensure_initialized_locked()
            versions: list[HarnessVersionRecord] = self._read_jsonl_models(
                self.versions_path, HarnessVersionRecord
            )
            return versions

    def get_version(self, version_id_or_digest: str) -> HarnessVersionRecord | None:
        key = version_id_or_digest.strip()
        for ver in reversed(self.list_versions()):
            if ver.version_id == key or ver.digest == key or ver.digest.startswith(key):
                return ver
        return None

    def list_branches(
        self,
        *,
        limit: int = 50,
        decision: BranchDecision | None = None,
        scope: HarnessScope | None = None,
    ) -> list[HarnessBranchRecord]:
        with self._lock:
            self._ensure_initialized_locked()
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            filtered = [
                b
                for b in branches
                if (decision is None or b.decision == decision)
                and (scope is None or b.scope == scope)
            ]
            filtered.reverse()
            return filtered[: max(1, limit)]

    def get_branch(self, branch_id: str) -> HarnessBranchRecord | None:
        key = branch_id.strip()
        with self._lock:
            self._ensure_initialized_locked()
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            for branch in reversed(branches):
                if branch.branch_id == key:
                    return branch
            return None

    def find_tested_digest(
        self,
        digest: str,
        *,
        exclude_branch_id: str | None = None,
    ) -> HarnessBranchRecord | None:
        """Return a prior tested branch with the exact same canonical harness digest."""
        with self._lock:
            self._ensure_initialized_locked()
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            for branch in branches:
                if exclude_branch_id and branch.branch_id == exclude_branch_id:
                    continue
                if branch.candidate_digest == digest and branch.decision in {
                    "accepted",
                    "rejected",
                }:
                    return branch
            return None

    def stage_candidate_branch(
        self,
        *,
        scope: HarnessScope,
        file_updates: Mapping[str, str],
        deleted_files: Sequence[str] = (),
        change_manifest: ChangeManifest,
        created_by: str = "agent",
        parent_version_id: str | None = None,
        grafted_from_branches: Sequence[str] = (),
    ) -> HarnessBranchRecord:
        """Stage a scoped candidate edit, auto-reverting out-of-scope edits & recording diff."""
        with self._lock:
            active = self._ensure_initialized_locked()
            versions: list[HarnessVersionRecord] = self._read_jsonl_models(
                self.versions_path, HarnessVersionRecord
            )
            parent = active
            if parent_version_id is not None:
                found = next((v for v in versions if v.version_id == parent_version_id), None)
                if found is None:
                    raise KeyError(f"Unknown parent harness version: {parent_version_id!r}")
                parent = found

            candidate_files = dict(parent.files)
            reverted_out_of_scope: list[str] = []

            for raw_path, content in file_updates.items():
                norm_path = normalize_harness_relpath(raw_path)
                if not path_in_harness_scope(norm_path, scope):
                    reverted_out_of_scope.append(norm_path)
                    continue
                candidate_files[norm_path] = content

            for raw_del in deleted_files:
                norm_del = normalize_harness_relpath(raw_del)
                if not path_in_harness_scope(norm_del, scope):
                    reverted_out_of_scope.append(norm_del)
                    continue
                candidate_files.pop(norm_del, None)

            reverted_out_of_scope = sorted(set(reverted_out_of_scope))
            changed_files, unified_diff = compute_unified_harness_diff(
                parent.files, candidate_files
            )
            candidate_digest = compute_harness_digest(candidate_files)

            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            dup_branch: HarnessBranchRecord | None = None
            for existing in branches:
                if existing.candidate_digest == candidate_digest and existing.decision in {
                    "accepted",
                    "rejected",
                }:
                    dup_branch = existing
                    break

            is_same_as_active = candidate_digest == parent.digest
            branch_id = f"br_{uuid.uuid4().hex[:10]}"
            branch = HarnessBranchRecord(
                branch_id=branch_id,
                parent_version_id=parent.version_id,
                parent_digest=parent.digest,
                candidate_digest=candidate_digest,
                scope=scope,
                changed_files=changed_files,
                reverted_out_of_scope_files=reverted_out_of_scope,
                candidate_files=candidate_files,
                unified_diff=unified_diff,
                change_manifest=change_manifest,
                decision="rejected" if (dup_branch is not None or is_same_as_active) else "pending",
                decision_reason=(
                    f"Duplicate harness digest already evaluated in branch {dup_branch.branch_id} "
                    f"(decision={dup_branch.decision}); suppressed to prevent multiple-testing p-hacking."
                    if dup_branch is not None
                    else (
                        "Candidate produces identical digest to parent harness (no effective diff)."
                        if is_same_as_active
                        else ""
                    )
                ),
                is_duplicate_digest=(dup_branch is not None or is_same_as_active),
                duplicate_of_branch_id=dup_branch.branch_id if dup_branch is not None else None,
                grafted_from_branches=list(grafted_from_branches),
                created_by=created_by,
                decided_at=(
                    datetime.now(UTC).isoformat()
                    if (dup_branch is not None or is_same_as_active)
                    else None
                ),
            )
            branches.append(branch)
            self._write_jsonl_models(self.branches_path, "branches.jsonl", branches)
            self._write_branch_artifacts(branch)
            return branch

    def update_branch(
        self,
        branch_id: str,
        *,
        guard_report: dict[str, Any] | None = None,
        shuffled_audit: dict[str, Any] | None = None,
        replay_report: dict[str, Any] | None = None,
        credit_assignment: Sequence[GateCreditOutcome] | None = None,
        credit_accuracy: float | None = None,
        decision: BranchDecision | None = None,
        decision_reason: str | None = None,
        promoted_version_id: str | None = None,
    ) -> HarnessBranchRecord:
        """Update evaluation metadata and verdict for an existing branch."""
        with self._lock:
            self._ensure_initialized_locked()
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            idx = next(
                (i for i, b in enumerate(branches) if b.branch_id == branch_id),
                None,
            )
            if idx is None:
                raise KeyError(f"Unknown harness branch: {branch_id!r}")

            cur = branches[idx]
            updates: dict[str, Any] = {}
            if guard_report is not None:
                updates["guard_report"] = guard_report
            if shuffled_audit is not None:
                updates["shuffled_audit"] = shuffled_audit
            if replay_report is not None:
                updates["replay_report"] = replay_report
            if credit_assignment is not None:
                updates["credit_assignment"] = list(credit_assignment)
            if credit_accuracy is not None:
                updates["credit_accuracy"] = credit_accuracy
            if decision is not None:
                updates["decision"] = decision
                updates["decided_at"] = datetime.now(UTC).isoformat()
            if decision_reason is not None:
                updates["decision_reason"] = decision_reason
            if promoted_version_id is not None:
                updates["promoted_version_id"] = promoted_version_id

            updated = cur.model_copy(update=updates)
            branches[idx] = updated
            self._write_jsonl_models(self.branches_path, "branches.jsonl", branches)
            self._write_branch_artifacts(updated)
            return updated

    def promote_branch(
        self,
        branch_id: str,
        *,
        actor: str = "operator",
        operator_version_id: str | None = None,
        reason: str = "",
    ) -> tuple[HarnessVersionRecord, HarnessBranchRecord]:
        """Atomically promote a verified candidate branch to active version `k{N}`."""
        with self._lock:
            self._ensure_initialized_locked()
            versions: list[HarnessVersionRecord] = self._read_jsonl_models(
                self.versions_path, HarnessVersionRecord
            )
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            b_idx = next((i for i, b in enumerate(branches) if b.branch_id == branch_id), None)
            if b_idx is None:
                raise KeyError(f"Unknown harness branch: {branch_id!r}")
            branch = branches[b_idx]

            next_k = 1
            for ver in versions:
                match = _VERSION_NUM_RE.match(ver.version_id)
                if match:
                    next_k = max(next_k, int(match.group(1)) + 1)
            new_version_id = f"k{next_k}"

            updated_versions = [
                v.model_copy(update={"status": "superseded"}) if v.status == "active" else v
                for v in versions
            ]
            new_version = HarnessVersionRecord(
                version_id=new_version_id,
                parent_version_id=branch.parent_version_id,
                digest=branch.candidate_digest,
                scope=branch.scope,
                status="active",
                source_branch_id=branch.branch_id,
                operator_version_id=operator_version_id,
                files=dict(branch.candidate_files),
                created_by=actor,
            )
            updated_versions.append(new_version)
            self._write_jsonl_models(self.versions_path, "versions.jsonl", updated_versions)
            self._materialize_active_tree(new_version.files)

            final_reason = (
                reason.strip()
                or branch.decision_reason
                or f"Promoted to {new_version_id} by {actor}."
            )
            updated_branch = branch.model_copy(
                update={
                    "decision": "accepted",
                    "decision_reason": final_reason,
                    "promoted_version_id": new_version_id,
                    "decided_at": datetime.now(UTC).isoformat(),
                }
            )
            branches[b_idx] = updated_branch
            self._write_jsonl_models(self.branches_path, "branches.jsonl", branches)
            self._write_branch_artifacts(updated_branch)
            return new_version, updated_branch

    def rollback_to_version(
        self,
        target_version_id: str,
        *,
        reason: str,
        actor: str = "operator",
    ) -> tuple[HarnessVersionRecord, HarnessBranchRecord]:
        """Atomically roll back active Zone-B harness to a prior snapshot (`h0`, `k1`, ...)."""
        with self._lock:
            current_active = self._ensure_initialized_locked()
            versions: list[HarnessVersionRecord] = self._read_jsonl_models(
                self.versions_path, HarnessVersionRecord
            )
            target_idx = next(
                (i for i, v in enumerate(versions) if v.version_id == target_version_id),
                None,
            )
            if target_idx is None:
                raise KeyError(f"Unknown harness version for rollback: {target_version_id!r}")

            updated_versions: list[HarnessVersionRecord] = []
            for idx, ver in enumerate(versions):
                if idx == target_idx:
                    updated_versions.append(ver.model_copy(update={"status": "active"}))
                elif ver.status == "active":
                    updated_versions.append(ver.model_copy(update={"status": "rolled_back"}))
                else:
                    updated_versions.append(ver)

            restored = updated_versions[target_idx]
            self._write_jsonl_models(self.versions_path, "versions.jsonl", updated_versions)
            self._materialize_active_tree(restored.files)

            changed_files, unified_diff = compute_unified_harness_diff(
                current_active.files, restored.files
            )
            manifest = ChangeManifest(
                mechanism=f"Rollback triggered from {current_active.version_id} to {restored.version_id}: {reason}",
                change=f"Restore harness snapshot {restored.version_id} ({restored.digest[:12]}).",
                components=changed_files or ["memory.md"],
                expected={
                    "reliability": GateExpectation(
                        direction="raise",
                        size="restore_baseline",
                        why=reason or "Revert regression to known-good harness snapshot.",
                    )
                },
            )
            branches: list[HarnessBranchRecord] = self._read_jsonl_models(
                self.branches_path, HarnessBranchRecord
            )
            rb_branch = HarnessBranchRecord(
                branch_id=f"br_rb_{uuid.uuid4().hex[:8]}",
                parent_version_id=current_active.version_id,
                parent_digest=current_active.digest,
                candidate_digest=restored.digest,
                scope="all",
                changed_files=changed_files,
                candidate_files=dict(restored.files),
                unified_diff=unified_diff,
                change_manifest=manifest,
                decision="rolled_back",
                decision_reason=f"Rolled back to {restored.version_id} by {actor}: {reason}",
                promoted_version_id=restored.version_id,
                created_by=actor,
                decided_at=datetime.now(UTC).isoformat(),
            )
            branches.append(rb_branch)
            self._write_jsonl_models(self.branches_path, "branches.jsonl", branches)
            self._write_branch_artifacts(rb_branch)
            return restored, rb_branch

    def save_protocol_freeze(
        self,
        campaign_id: str,
        *,
        config_digest: str,
        component_digests: Mapping[str, str],
        notes: str = "",
        created_by: str = "operator",
    ) -> ProtocolFreezeRecord:
        """Persist a frozen `protocol.json` campaign snapshot."""
        clean_id = campaign_id.strip()
        if not clean_id:
            raise ValueError("campaign_id must not be empty.")
        with self._lock:
            active = self._ensure_initialized_locked()
            all_components = dict(sorted(component_digests.items()))
            all_components["harness_digest"] = active.digest
            all_components["config_digest"] = config_digest
            protocol_digest = compute_sha256_hex(
                json.dumps(all_components, sort_keys=True, separators=(",", ":"))
            )
            record = ProtocolFreezeRecord(
                campaign_id=clean_id,
                protocol_digest=protocol_digest,
                harness_version_id=active.version_id,
                harness_digest=active.digest,
                config_digest=config_digest,
                component_digests=all_components,
                notes=notes.strip(),
                created_by=created_by,
            )
            records: list[ProtocolFreezeRecord] = self._read_jsonl_models(
                self.protocols_path, ProtocolFreezeRecord
            )
            records = [r for r in records if r.campaign_id != clean_id]
            records.append(record)
            self._write_jsonl_models(self.protocols_path, "protocols.jsonl", records)
            self.protocols_dir.mkdir(parents=True, exist_ok=True)
            safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", clean_id)[:80]
            atomic_write_text(
                self.protocols_dir / f"{safe_slug}.protocol.json",
                json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            )
            return record

    def list_protocols(self) -> list[ProtocolFreezeRecord]:
        with self._lock:
            self._ensure_initialized_locked()
            records: list[ProtocolFreezeRecord] = self._read_jsonl_models(
                self.protocols_path, ProtocolFreezeRecord
            )
            records.reverse()
            return records

    def get_protocol(self, campaign_id: str) -> ProtocolFreezeRecord | None:
        key = campaign_id.strip()
        for rec in self.list_protocols():
            if rec.campaign_id == key:
                return rec
        return None

    def verify_protocol_freeze(
        self,
        campaign_id: str,
        *,
        current_config_digest: str,
        current_component_digests: Mapping[str, str],
        allow_protocol_change: bool = False,
    ) -> ProtocolVerificationResult:
        """Verify live campaign state against a frozen `protocol.json` snapshot."""
        frozen = self.get_protocol(campaign_id)
        if frozen is None:
            return ProtocolVerificationResult(
                campaign_id=campaign_id,
                exists=False,
                matched=False,
                allow_protocol_change=allow_protocol_change,
                detail=f"No frozen protocol.json found for campaign {campaign_id!r}.",
            )
        active = self.get_active_version()
        current_all = dict(sorted(current_component_digests.items()))
        current_all["harness_digest"] = active.digest
        current_all["config_digest"] = current_config_digest
        current_digest = compute_sha256_hex(
            json.dumps(current_all, sort_keys=True, separators=(",", ":"))
        )
        drifted: list[str] = []
        for comp in sorted(set(frozen.component_digests.keys()) | set(current_all.keys())):
            if frozen.component_digests.get(comp) != current_all.get(comp):
                drifted.append(comp)
        matched = len(drifted) == 0
        if matched:
            detail = f"Campaign {campaign_id!r} matches frozen protocol {frozen.protocol_digest[:12]}."
        elif allow_protocol_change:
            detail = (
                f"Protocol drift detected on {', '.join(drifted)} "
                f"(allowed via allow_protocol_change=True)."
            )
        else:
            detail = (
                f"Protocol drift BLOCKED for campaign {campaign_id!r}: "
                f"drifted components = {', '.join(drifted)} "
                f"(expected {frozen.protocol_digest[:12]}, got {current_digest[:12]})."
            )
        return ProtocolVerificationResult(
            campaign_id=campaign_id,
            exists=True,
            matched=matched or allow_protocol_change,
            allow_protocol_change=allow_protocol_change,
            expected_protocol_digest=frozen.protocol_digest,
            current_protocol_digest=current_digest,
            drifted_components=drifted,
            detail=detail,
        )


__all__ = [
    "DEFAULT_HARNESS_FILES",
    "HARNESS_ARTIFACT_PREFIX",
    "HARNESS_EDITOR_SCOPES",
    "HARNESS_REL_DIR",
    "HARNESS_SCHEMA_VERSION",
    "BranchDecision",
    "ChangeManifest",
    "GateCreditOutcome",
    "GateDirection",
    "GateExpectation",
    "HarnessBranchRecord",
    "HarnessScope",
    "HarnessVersionRecord",
    "HarnessVersionStatus",
    "ProtocolFreezeRecord",
    "ProtocolVerificationResult",
    "ZoneBHarnessStore",
    "compute_harness_digest",
    "compute_unified_harness_diff",
    "normalize_harness_relpath",
    "path_in_harness_scope",
    "validate_change_manifest",
]
