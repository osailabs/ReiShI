"""Adversarial multi-agent role runtime: Skeptic audits and autonomous Architect cycles."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reishi.common.config import ReishiConfig
from reishi.common.enums import ExperimentAxis, HardwareValidityFlag, NoveltyStatus, RunStatus
from reishi.connectors.literature_feed import (
    LiteratureIngestBatch,
    literature_item_to_paper_record,
)
from reishi.connectors.model_providers import (
    ChatMessage,
    ModelCompletionRequest,
    ModelProviderRouter,
    ProviderError,
)
from reishi.orchestrator.anti_goodhart import CapabilityRegressionMatrixReport
from reishi.orchestrator.headroom import compute_headroom_attribution
from reishi.storage.archive_repo import (
    ArchiveRepository,
    ExperimentCreate,
    IdeaCreate,
    JournalEntryCreate,
    PriorArtQuery,
)
from reishi.storage.database import DatabaseManager
from reishi.storage.harness_store import ZoneBHarnessStore
from reishi.storage.literature_store import (
    LiteratureKnowledgeStore,
    normalize_db_source_kind,
)
from reishi.storage.models import (
    AgentReview,
    Experiment,
    ExternalLiteratureFeed,
    Run,
)
from reishi.storage.run_evidence import load_run_evidence
from reishi.storage.telemetry_query import DuckDBTelemetryReader
from reishi.storage.verification import recorded_checks

AgentRoleName = Literal[
    "architect", "implementer", "skeptic", "corpus_scientist", "strategist"
]
SkepticVerdict = Literal["approve_promotion", "request_follow_up", "reject_confounded"]
ProposalSource = Literal["idea_inbox", "headroom_engine", "architect_llm"]
CycleAction = Literal[
    "queued_experiment", "skipped_duplicate", "refined_precedent", "idle_no_opportunity"
]

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_ARENA_TO_AXIS: dict[str, ExperimentAxis] = {
    "systems_kernels": ExperimentAxis.KERNELS,
    "precision_stability": ExperimentAxis.PRECISION_STABILITY,
    "optimization": ExperimentAxis.OPTIMIZER_SCHEDULE,
    "weight_space": ExperimentAxis.WEIGHT_SPACE,
    "data": ExperimentAxis.CORPUS,
    "architecture_attention": ExperimentAxis.ARCHITECTURE,
}


def _esc_sql(value: str) -> str:
    return value.replace("'", "''")


def _parse_axis(raw: str | None) -> ExperimentAxis:
    if raw is None:
        return ExperimentAxis.ARCHITECTURE
    try:
        return ExperimentAxis(raw)
    except ValueError:
        return ExperimentAxis.ARCHITECTURE


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    match = _JSON_BLOCK_RE.search(stripped)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        return None
    return None


class SkepticAuditResult(BaseModel):
    """Structured outcome persisted to `reishi.agent_reviews` by the adversarial Skeptic role."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str
    run_id: str
    experiment_id: str
    verdict: SkepticVerdict
    checks_json: dict[str, bool]
    unobserved_checks: list[str] = Field(default_factory=list)
    objections: list[str]
    summary: str
    llm_provider_used: str | None = None


class AutonomousProposal(BaseModel):
    """Concrete experiment proposal synthesized by the inbox, headroom engine, or Architect LLM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    minimal_diff_summary: str = Field(min_length=1)
    config_json: dict[str, Any] = Field(default_factory=dict)
    diff_categories: list[str] = Field(default_factory=list)
    source: ProposalSource


class AutonomousCycleResult(BaseModel):
    """Outcome of a single autonomous Architect -> Prior-Art Gate -> Archive cycle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal: AutonomousProposal | None = None
    prior_art_classification: str | None = None
    action_taken: CycleAction
    experiment_id: str | None = None
    journal_decision_id: str | None = None
    notes: str


class MultiAgentOrchestrator:
    """Coordinates adversarial Skeptic audits and autonomous hypothesis-generation cycles."""

    def __init__(
        self,
        cfg: ReishiConfig,
        db: DatabaseManager,
        archive: ArchiveRepository,
        *,
        router: ModelProviderRouter | None = None,
        harness_store: ZoneBHarnessStore | None = None,
    ) -> None:
        self._cfg = cfg
        self._db = db
        self._archive = archive
        self._router = router
        self._harness_store = harness_store

    def _active_harness_context_block(self) -> str:
        """Build a concise prompt supplement from active Zone-B harness files."""
        if self._harness_store is None:
            return ""
        try:
            active = self._harness_store.get_active_version()
        except Exception:
            return ""
        parts: list[str] = [f"[Active Zone-B Harness {active.version_id} ({active.digest[:10]})]"]
        memory_md = active.files.get("memory.md", "").strip()
        if memory_md:
            parts.append("Distilled Memory:\n" + memory_md[:900])
        guardrails_md = active.files.get("guardrails.md", "").strip()
        if guardrails_md:
            parts.append("Active Guardrails:\n" + guardrails_md[:700])
        return "\n\n".join(parts)

    def _parse_llm_skeptic_response(
        self, content: str
    ) -> tuple[SkepticVerdict | None, list[str]]:
        parsed = _extract_json_object(content)
        if parsed is not None:
            raw_verdict = str(parsed.get("verdict", "")).strip()
            verdict: SkepticVerdict | None = None
            if raw_verdict == "approve_promotion":
                verdict = "approve_promotion"
            elif raw_verdict == "request_follow_up":
                verdict = "request_follow_up"
            elif raw_verdict == "reject_confounded":
                verdict = "reject_confounded"

            raw_objections = parsed.get("objections")
            objections = (
                [str(item).strip() for item in raw_objections if str(item).strip()]
                if isinstance(raw_objections, list)
                else []
            )
            return verdict, objections

        lower = content.lower()
        if "reject_confounded" in lower or "reject" in lower:
            return "reject_confounded", [content.strip()[:240]]
        if "request_follow_up" in lower or "follow_up" in lower:
            return "request_follow_up", [content.strip()[:240]]
        if "approve_promotion" in lower or "approve" in lower:
            return "approve_promotion", []
        return None, []

    def run_adversarial_skeptic_audit(
        self,
        run_id: str,
        *,
        telemetry_reader: DuckDBTelemetryReader | None = None,
        domain_regression_report: CapabilityRegressionMatrixReport | None = None,
        min_sqnr_db: float = 18.0,
        use_llm_review: bool = False,
    ) -> SkepticAuditResult:
        """Audit a candidate run with deterministic checks + optional Skeptic LLM review."""
        with self._db.session() as sess:
            run = sess.get(Run, run_id)
            if run is None:
                raise LookupError(f"Run '{run_id}' not found.")
            exp = sess.get(Experiment, run.experiment_id)
            if exp is None:
                raise LookupError(
                    f"Experiment '{run.experiment_id}' not found for run '{run_id}'."
                )

            exp_id = exp.experiment_id
            op_version_id = exp.operator_version_id
            exp_title = exp.title
            exp_axis = exp.axis
            exp_hypothesis = exp.hypothesis
            run_status = run.status
            run_hw_flag = run.hardware_validity_flag
            verification = recorded_checks(run)
            run_direct_flops = float(run.direct_flops)
            run_all_in_flops = float(run.all_in_flops)
            run_m_flop = run.m_flop

        objections: list[str] = []

        run_completed = run_status == RunStatus.COMPLETED.value
        if not run_completed:
            objections.append(f"Run status is '{run_status}', expected 'completed'.")

        hardware_clean = run_hw_flag == HardwareValidityFlag.CLEAN.value
        if not hardware_clean:
            objections.append(
                f"Hardware validity flag is '{run_hw_flag}' (potential throttle/straggler confound)."
            )

        failed = [name for name, passed in verification.items() if not passed]
        if failed:
            objections.append(f"Failed preflight checks include {', '.join(failed)}.")

        no_hidden_flops = (run_direct_flops > 0.0) and (run_all_in_flops >= run_direct_flops)
        if not no_hidden_flops:
            objections.append(
                f"FLOP accounting invalid: all_in_flops={run_all_in_flops:.3e}, "
                f"direct_flops={run_direct_flops:.3e} (expected all_in >= direct > 0)."
            )

        precision_healthy: bool | None = None
        evaluation_consistent: bool | None = None
        if telemetry_reader is not None:
            facts = load_run_evidence(telemetry_reader, [run_id])[run_id]
            if facts.has_eval_conflicts:
                evaluation_consistent = False
                objections.append("Evaluation evidence conflicts. Inspect get_run_evidence.")
            elif facts.eval_consistent and not facts.eval_missing_totals:
                evaluation_consistent = True
            res = telemetry_reader.query_metrics_sql(
                "SELECT COUNT(*), MIN(sqnr_db) FROM precision_metrics "
                f"WHERE run_id = '{_esc_sql(run_id)}'",
                limit=1,
            )
            if res.rows:
                count_val = int(res.rows[0][0] or 0)
                min_sqnr_raw = res.rows[0][1]
                if count_val > 0 and min_sqnr_raw is not None:
                    min_sqnr = float(min_sqnr_raw)
                    precision_healthy = min_sqnr >= min_sqnr_db
                    if not precision_healthy:
                        objections.append(
                            f"Low precision health: MIN(sqnr_db)={min_sqnr:.2f} dB "
                            f"< threshold {min_sqnr_db:.2f} dB."
                        )

        no_domain_cherry_picking = (
            domain_regression_report.passed if domain_regression_report is not None else None
        )
        if domain_regression_report is not None and not no_domain_cherry_picking:
            domains = ", ".join(domain_regression_report.regressed_domains)
            objections.append(
                f"Capability regression detected on domains: {domains}."
            )

        observations = {
            "run_completed": run_completed,
            "hardware_clean": hardware_clean,
            "causality_passed": verification.get("future_token_causality"),
            "eval_arithmetic_consistent": evaluation_consistent,
            "no_hidden_flops": no_hidden_flops,
            "precision_healthy": precision_healthy,
            "no_domain_cherry_picking": no_domain_cherry_picking,
            **{f"preflight.{k}": v for k, v in verification.items() if k != "future_token_causality"},
        }
        checks = {name: ok for name, ok in observations.items() if ok is not None}
        unobserved = [name for name, ok in observations.items() if ok is None]

        llm_provider_used: str | None = None
        llm_verdict: SkepticVerdict | None = None
        if use_llm_review and self._router is not None:
            harness_ctx = self._active_harness_context_block()
            prompt = (
                f"Audit candidate run '{run_id}' for experiment '{exp_title}' "
                f"(axis={exp_axis}, m_flop={run_m_flop}).\n"
                f"Hypothesis: {exp_hypothesis}\n"
                f"Deterministic checks (null means unobserved): {json.dumps(observations)}\n"
                f"Current objections: {json.dumps(objections)}\n"
                + (f"\n{harness_ctx}\n" if harness_ctx else "")
                + 'Respond with JSON: {"verdict": "approve_promotion" | '
                '"request_follow_up" | "reject_confounded", "objections": [...]}.'
            )
            try:
                resp = self._router.complete_for_role(
                    "skeptic",
                    ModelCompletionRequest(
                        messages=[
                            ChatMessage(
                                role="system",
                                content=(
                                    "You are the Adversarial Skeptic auditor for ReiShI. "
                                    "Actively try to refute confounded or leaky promotion candidates."
                                ),
                            ),
                            ChatMessage(role="user", content=prompt),
                        ],
                        temperature=0.0,
                    ),
                )
                llm_provider_used = resp.provider_id
                llm_verdict, llm_objections = self._parse_llm_skeptic_response(resp.content)
                if llm_verdict in ("reject_confounded", "request_follow_up"):
                    if llm_objections:
                        for obj in llm_objections:
                            objections.append(f"[{resp.provider_id}] {obj}")
                    else:
                        objections.append(
                            f"[{resp.provider_id}] Skeptic LLM flagged verdict '{llm_verdict}'."
                        )
            except ProviderError:
                llm_provider_used = None
                llm_verdict = None

        critical_failed = not (
            hardware_clean
            and not failed
            and evaluation_consistent is not False
            and no_hidden_flops
            and no_domain_cherry_picking is not False
        )
        verdict: SkepticVerdict
        if critical_failed or llm_verdict == "reject_confounded":
            verdict = "reject_confounded"
        elif not run_completed or precision_healthy is False or llm_verdict == "request_follow_up":
            verdict = "request_follow_up"
        else:
            verdict = "approve_promotion"

        if verdict == "approve_promotion":
            summary = f"Skeptic approved run '{run_id}': {len(checks)} observed checks passed."
        else:
            summary = (
                f"Skeptic verdict '{verdict}' for run '{run_id}': "
                + "; ".join(objections[:3])
            )

        if unobserved:
            summary += f" No result for {', '.join(unobserved)}."
        with self._db.session() as sess:
            review = AgentReview(
                run_id=run_id,
                experiment_id=exp_id,
                reviewer_role="skeptic",
                operator_version_id=op_version_id,
                verdict=verdict,
                checks_json=dict(checks),
                objections=list(objections),
                summary=summary,
            )
            sess.add(review)
            sess.flush()
            sess.refresh(review)
            review_id = review.review_id

        return SkepticAuditResult(
            review_id=review_id,
            run_id=run_id,
            experiment_id=exp_id,
            verdict=verdict,
            checks_json=checks,
            unobserved_checks=unobserved,
            objections=objections,
            summary=summary,
            llm_provider_used=llm_provider_used,
        )

    def _synthesize_from_headroom(
        self,
        telemetry_reader: DuckDBTelemetryReader,
    ) -> AutonomousProposal | None:
        report = compute_headroom_attribution(telemetry_reader, self._archive)
        if not report.ranked_opportunities:
            return None

        top_arena_name = report.ranked_opportunities[0]
        top_arena = report.arenas[top_arena_name]
        axis = _ARENA_TO_AXIS.get(top_arena_name, ExperimentAxis.ARCHITECTURE)
        drag = top_arena.top_drag or "general_headroom"
        action = (
            top_arena.recommended_action
            or f"Target highest headroom arena '{top_arena_name}' (score={top_arena.score:.2f})."
        )

        if self._router is not None:
            harness_ctx = self._active_harness_context_block()
            prompt = (
                f"Propose a single high-EV experiment for top headroom arena '{top_arena_name}' "
                f"(score={top_arena.score:.3f}, top_drag='{drag}').\n"
                f"Evidence: {json.dumps(top_arena.evidence, default=str)}\n"
                f"Suggested action: {action}\n"
                + (f"\n{harness_ctx}\n" if harness_ctx else "")
                + 'Respond with JSON: {"title": "...", "hypothesis": "...", '
                '"minimal_diff_summary": "...", "config_json": {...}, '
                '"diff_categories": [...]}.'
            )
            try:
                resp = self._router.complete_for_role(
                    "architect",
                    ModelCompletionRequest(
                        messages=[
                            ChatMessage(
                                role="system",
                                content=(
                                    "You are the Architect role for ReiShI. Synthesize a concise, "
                                    "isolated, falsifiable experiment targeting the top bottleneck."
                                ),
                            ),
                            ChatMessage(role="user", content=prompt),
                        ],
                        temperature=0.2,
                    ),
                )
                parsed = _extract_json_object(resp.content)
                if parsed is not None:
                    title = str(parsed.get("title") or "").strip()
                    hypothesis = str(parsed.get("hypothesis") or "").strip()
                    minimal_diff = str(parsed.get("minimal_diff_summary") or "").strip()
                    cfg_json = parsed.get("config_json")
                    diff_cats = parsed.get("diff_categories")
                    if title and hypothesis and minimal_diff:
                        return AutonomousProposal(
                            title=title,
                            hypothesis=hypothesis,
                            axis=axis.value,
                            minimal_diff_summary=minimal_diff,
                            config_json=dict(cfg_json) if isinstance(cfg_json, dict) else {},
                            diff_categories=(
                                [str(c) for c in diff_cats]
                                if isinstance(diff_cats, list)
                                else [top_arena_name, drag]
                            ),
                            source="architect_llm",
                        )
            except ProviderError:
                pass

        return AutonomousProposal(
            title=f"Address {drag} in {top_arena_name}",
            hypothesis=(
                f"Mitigating '{drag}' in arena '{top_arena_name}' "
                f"(headroom_score={top_arena.score:.3f}) should improve frontier efficiency. "
                f"{action}"
            ),
            axis=axis.value,
            minimal_diff_summary=action,
            config_json={
                "arena": top_arena_name,
                "top_drag": drag,
                "headroom_score": round(top_arena.score, 6),
                "evidence_keys": sorted(top_arena.evidence.keys()),
            },
            diff_categories=[top_arena_name, drag],
            source="headroom_engine",
        )

    def run_autonomous_cycle(
        self,
        telemetry_reader: DuckDBTelemetryReader,
        *,
        base_git_sha: str = "0" * 40,
        session_id: str = "autonomous-loop",
    ) -> AutonomousCycleResult:
        """Select a proposal from `idea_inbox` or headroom attribution, gate on prior art, and enqueue."""
        queued_ideas = self._archive.list_idea_inbox(status="queued", limit=1)
        inbox_idea = queued_ideas[0] if queued_ideas else None

        proposal: AutonomousProposal | None
        if inbox_idea is not None:
            resolved_axis = _parse_axis(inbox_idea.axis)
            proposal = AutonomousProposal(
                title=inbox_idea.title,
                hypothesis=inbox_idea.description,
                axis=resolved_axis.value,
                minimal_diff_summary=inbox_idea.description,
                config_json={
                    "idea_id": inbox_idea.idea_id,
                    "source": inbox_idea.source,
                    "title": inbox_idea.title,
                    "axis": resolved_axis.value,
                },
                diff_categories=[resolved_axis.value, "idea_inbox"],
                source="idea_inbox",
            )
        else:
            proposal = self._synthesize_from_headroom(telemetry_reader)

        if proposal is None:
            return AutonomousCycleResult(
                proposal=None,
                prior_art_classification=None,
                action_taken="idle_no_opportunity",
                experiment_id=None,
                journal_decision_id=None,
                notes="No queued ideas or actionable headroom opportunities found.",
            )

        axis_enum = _parse_axis(proposal.axis)
        prior_art = self._archive.check_idea_prior_art(
            PriorArtQuery(
                title=proposal.title,
                hypothesis=proposal.hypothesis,
                axis=axis_enum,
                diff_categories=proposal.diff_categories,
                config_diff=proposal.config_json,
            )
        )
        prior_art_dict = prior_art.model_dump(mode="json")

        if prior_art.classification == "already_done":
            if inbox_idea is not None:
                self._archive.update_idea_status(
                    inbox_idea.idea_id,
                    "skipped_duplicate",
                    prior_art_report=prior_art_dict,
                )
            journal = self._archive.record_journal_entry(
                JournalEntryCreate(
                    session_id=session_id,
                    agent_role="architect",
                    action_type="prior_art_checked",
                    summary=f"Skipped duplicate proposal '{proposal.title}'.",
                    rationale=prior_art.suggested_action,
                )
            )
            return AutonomousCycleResult(
                proposal=proposal,
                prior_art_classification=prior_art.classification,
                action_taken="skipped_duplicate",
                experiment_id=None,
                journal_decision_id=journal.decision_id,
                notes=prior_art.suggested_action,
            )

        if prior_art.classification == "closest_precedent_found":
            novelty_status = prior_art.recommended_novelty_status
            precedent_ids = [p.experiment_id for p in prior_art.closest_precedents[:3]]
            action_taken: CycleAction = "refined_precedent"
        else:
            novelty_status = NoveltyStatus.NOVEL
            precedent_ids = []
            action_taken = "queued_experiment"

        experiment, _ = self._archive.create_experiment(
            ExperimentCreate(
                title=proposal.title,
                axis=axis_enum,
                hypothesis=proposal.hypothesis,
                minimal_diff_summary=proposal.minimal_diff_summary,
                base_git_sha=base_git_sha,
                config_json=proposal.config_json,
                novelty_status=novelty_status,
                closest_precedent_ids=precedent_ids,
                prior_art_delta_summary=prior_art.suggested_action,
                diff_categories=proposal.diff_categories,
                created_by=f"architect:{proposal.source}",
            )
        )

        if inbox_idea is not None:
            self._archive.update_idea_status(
                inbox_idea.idea_id,
                "accepted",
                prior_art_report=prior_art_dict,
                spawned_experiment_id=experiment.experiment_id,
            )

        journal = self._archive.record_journal_entry(
            JournalEntryCreate(
                session_id=session_id,
                agent_role="architect",
                action_type="hypothesis_created",
                summary=(
                    f"Created experiment {experiment.short_code} "
                    f"({action_taken}) from {proposal.source}."
                ),
                rationale=prior_art.suggested_action,
                related_experiment_ids=[experiment.experiment_id],
            )
        )

        return AutonomousCycleResult(
            proposal=proposal,
            prior_art_classification=prior_art.classification,
            action_taken=action_taken,
            experiment_id=experiment.experiment_id,
            journal_decision_id=journal.decision_id,
            notes=(
                f"Spawned {experiment.short_code} ({experiment.experiment_id}) "
                f"with novelty_status={novelty_status.value}."
            ),
        )


class LiteraturePersistenceSummary(BaseModel):
    """Summary returned after persisting a `LiteratureIngestBatch` into the archive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feed_items_stored: int = Field(ge=0)
    ideas_enqueued: int = Field(ge=0)
    ideas_skipped_duplicate: int = Field(ge=0)


def ingest_literature_batch_to_archive(
    db: DatabaseManager,
    archive: ArchiveRepository,
    batch: LiteratureIngestBatch,
    *,
    literature_store: LiteratureKnowledgeStore | None = None,
) -> LiteraturePersistenceSummary:
    """Persist external literature items and queue novel distilled hypotheses into `idea_inbox`."""
    import sqlalchemy as sa

    feed_stored = 0
    hyps_by_url: dict[str, list[Any]] = {}
    for h in batch.distilled_hypotheses:
        hyps_by_url.setdefault(h.source_url, []).append(h)

    with db.session() as sess:
        for item in batch.items:
            existing = sess.execute(
                sa.select(ExternalLiteratureFeed).where(
                    ExternalLiteratureFeed.external_url == item.external_url
                )
            ).scalar_one_or_none()
            if existing is not None:
                continue
            item_hyps = [
                h.model_dump(mode="json")
                for h in hyps_by_url.get(item.external_url, ())
            ]
            pub_date = item.published_at.date() if item.published_at is not None else None
            sess.add(
                ExternalLiteratureFeed(
                    source_kind=normalize_db_source_kind(item.source_kind),
                    external_url=item.external_url,
                    title=item.title,
                    published_at=pub_date,
                    distilled_hypotheses=item_hyps,
                    axis_tags=list(item.axis_tags),
                    processed=bool(item_hyps),
                )
            )
            feed_stored += 1

    if literature_store is not None and batch.items:
        paper_records = [
            literature_item_to_paper_record(
                item,
                distilled_hypotheses=hyps_by_url.get(item.external_url, ()),
            )
            for item in batch.items
        ]
        literature_store.upsert_papers(paper_records)

    enqueued = 0
    skipped = 0
    for hyp in batch.distilled_hypotheses:
        prior = archive.check_idea_prior_art(
            PriorArtQuery(
                title=hyp.title,
                hypothesis=hyp.hypothesis,
                axis=hyp.axis,
                diff_categories=list(hyp.diff_categories),
            )
        )
        if prior.classification == "already_done":
            skipped += 1
            continue
        priority = max(1, min(100, round(hyp.relevance_score * 100.0)))
        archive.enqueue_idea(
            IdeaCreate(
                title=hyp.title,
                description=f"{hyp.hypothesis} (source: {hyp.source_url})",
                axis=hyp.axis,
                source="external_literature",
                priority=priority,
            )
        )
        enqueued += 1

    return LiteraturePersistenceSummary(
        feed_items_stored=feed_stored,
        ideas_enqueued=enqueued,
        ideas_skipped_duplicate=skipped,
    )


__all__ = [
    "AgentRoleName",
    "AutonomousCycleResult",
    "AutonomousProposal",
    "LiteraturePersistenceSummary",
    "MultiAgentOrchestrator",
    "SkepticAuditResult",
    "ingest_literature_batch_to_archive",
]
