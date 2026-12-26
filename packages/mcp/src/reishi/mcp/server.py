"""Official MCP v2.x ``MCPServer`` wiring for ReiShI progressive-disclosure tools."""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

from mcp import types
from mcp.server.mcpserver import MCPServer
from reishi.common.config import ReishiConfig
from reishi.connectors.literature_feed import ArxivFocusPreset, ArxivSortBy
from reishi.connectors.webhooks import WebhookEventKind, WebhookSeverity
from reishi.mcp.charts import ChartView, FrontierXAxis
from reishi.mcp.tools import ReishiMcpService
from reishi.orchestrator.approvals import ApprovalDecision, ApprovalKind, ApprovalStatus
from reishi.orchestrator.integrity import FeedbackVerdict
from reishi.orchestrator.integrity_learner import CustomRuleOperator, CustomRuleTarget
from reishi.storage.harness_store import HarnessScope
from reishi.storage.incident_repo import ErrorPhase, IncidentSeverity
from reishi.storage.mcp_traces import McpTraceLogger
from reishi.storage.run_evidence import RunTable

_SERVER_INSTRUCTIONS = (
    "ReiShI autonomous pretraining research control & observability server. "
    "Start with `get_research_context` (Layer 0) for full situational awareness, "
    "check measurements with `get_run_evidence`, or use `query_metrics_sql` (Layer 3) for "
    "read-only DuckDB SQL over Parquet telemetry. All mutating calls require an "
    "`idempotency_key`."
)


def _json_text(payload: Any) -> str:
    return json.dumps(payload, default=str)


def _text_block(payload: Any) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=_json_text(payload))]


class _TracingMCPServer(MCPServer):
    """MCPServer subclass that logs every tool invocation via `McpTraceLogger`."""

    def __init__(
        self,
        *,
        trace_logger: McpTraceLogger,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.reishi_trace_logger: McpTraceLogger = trace_logger

    def tool(self, *tool_args: Any, **tool_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:  # type: ignore[override]
        inner_decorator = super().tool(*tool_args, **tool_kwargs)
        trace_logger = self.reishi_trace_logger

        def _decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
            sig = inspect.signature(fn)
            explicit_name = tool_kwargs.get("name")
            tool_name = str(explicit_name) if explicit_name else fn.__name__

            @functools.wraps(fn)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                bound_args: dict[str, Any] = {}
                with contextlib.suppress(Exception):
                    bound = sig.bind_partial(*args, **kwargs)
                    bound.apply_defaults()
                    bound_args = dict(bound.arguments)
                t0 = time.perf_counter()
                try:
                    result = fn(*args, **kwargs)
                except BaseException as exc:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    with contextlib.suppress(Exception):
                        trace_logger.record(
                            tool_name,
                            bound_args,
                            status="error",
                            latency_ms=elapsed_ms,
                            error=exc,
                        )
                    raise
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                with contextlib.suppress(Exception):
                    trace_logger.record(
                        tool_name,
                        bound_args,
                        status="ok",
                        latency_ms=elapsed_ms,
                        raw_result=result,
                    )
                return result

            return cast(Callable[..., Any], inner_decorator(_wrapped))

        return _decorate


def create_mcp_server(
    cfg: ReishiConfig,
    *,
    base_dir: Path | None = None,
    service: ReishiMcpService | None = None,
    trace_logger: McpTraceLogger | None = None,
) -> MCPServer:
    """Create and configure the official MCP v2.x ``MCPServer`` with all ReiShI tools."""
    svc = service if service is not None else ReishiMcpService(cfg, base_dir=base_dir)
    logger = trace_logger if trace_logger is not None else McpTraceLogger(cfg, base_dir=base_dir)
    server = _TracingMCPServer(
        trace_logger=logger,
        name="reishi",
        version="0.1.0",
        instructions=_SERVER_INSTRUCTIONS,
    )

    # ------------------------------------------------------------------
    # Layer 0 — Complete Decision-Ready Snapshot
    # ------------------------------------------------------------------

    @server.tool(description="Layer 0 decision-ready research snapshot (optional PNG chart).")
    def get_research_context(
        eval_suite_id: str | None = None,
        include_frontier_chart: bool = False,
        max_tokens: int | None = None,
    ) -> list[types.ImageContent | types.TextContent]:
        payload, chart = svc.get_research_context(
            eval_suite_id=eval_suite_id,
            include_frontier_chart=include_frontier_chart,
            max_tokens=max_tokens,
        )
        blocks: list[types.ImageContent | types.TextContent] = []
        if chart is not None:
            blocks.append(
                types.ImageContent(
                    type="image",
                    data=chart.png_base64,
                    mime_type="image/png",
                )
            )
        blocks.append(types.TextContent(type="text", text=_json_text(payload)))
        return blocks

    # ------------------------------------------------------------------
    # Layer 1 — Digests, Archive Search & Visual Mirrors
    # ------------------------------------------------------------------

    @server.tool(description="Active frontier anchors, Pareto runs, and multiplier waterfall.")
    def get_frontier_state(
        eval_suite_id: str | None = None,
        axis_type: str | None = None,
        schedule_phase: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.get_frontier_state(
                eval_suite_id=eval_suite_id,
                axis_type=axis_type,
                schedule_phase=schedule_phase,
            )
        )

    @server.tool(description="Compact diagnostic digest for a single run vs. reference anchor.")
    def get_run_digest(
        run_id: str,
        reference_anchor_id: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.get_run_digest(run_id, reference_anchor_id=reference_anchor_id)
        )

    @server.tool(description=(
        "Check a run's full telemetry coverage, provenance and recommended follow-ups. "
        "Page through evaluations with recomputed BPB/log-PPL or any other run telemetry table. "
        "Suite, domain and issues_only filter evaluation rows only. "
        "Use next_offset for more rows. Arithmetic consistency does not prove test independence."
    ))
    def get_run_evidence(
        run_id: str,
        table: RunTable = "eval_results",
        eval_suite_id: str | None = None,
        domain: str | None = None,
        issues_only: bool = False,
        start_step: int | None = None,
        end_step: int | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[types.TextContent]:
        return _text_block(svc.get_run_evidence(
            run_id, table=table, eval_suite_id=eval_suite_id, domain=domain,
            issues_only=issues_only, start_step=start_step, end_step=end_step,
            limit=limit, offset=offset,
        ))

    @server.tool(description="Pre-execution novelty & prior-art check against the archive.")
    def check_idea_prior_art(
        title: str,
        hypothesis: str,
        axis: str | None = None,
        diff_categories: list[str] | None = None,
        config_diff: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_idea_prior_art(
                title=title,
                hypothesis=hypothesis,
                axis=axis,
                diff_categories=diff_categories,
                config_diff=config_diff,
                top_k=top_k,
            )
        )

    @server.tool(description="Hybrid semantic + structured search across prior experiments.")
    def search_archive(
        query: str = "",
        axis: str | None = None,
        verdicts: list[str] | None = None,
        failure_mode_tags: list[str] | None = None,
        include_negative_results: bool = True,
        limit: int = 15,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.search_archive(
                query=query,
                axis=axis,
                verdicts=verdicts,
                failure_mode_tags=failure_mode_tags,
                include_negative_results=include_negative_results,
                limit=limit,
            )
        )

    @server.tool(description="Search historical engineering incidents and error fingerprints.")
    def search_incidents(
        query: str = "",
        error_fingerprint: str | None = None,
        category: str | None = None,
        affected_components: list[str] | None = None,
        status: list[str] | None = None,
        limit: int = 10,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.search_incidents(
                query=query,
                error_fingerprint=error_fingerprint,
                category=category,
                affected_components=affected_components,
                status=status,
                limit=limit,
            )
        )

    @server.tool(description="Render high-contrast PNG chart + structured coordinate metadata.")
    def render_frontier_chart(
        view: ChartView = "bpb_vs_flops",
        run_ids: list[str] | None = None,
        x_axis: FrontierXAxis = "direct_flops",
        eval_suite_id: str | None = None,
        include_external_models: bool = True,
        cpt_policy: Literal["accounted_only", "from_scratch_only", "cpt_only", "all"] = "accounted_only",
        base_checkpoint: str | None = None,
    ) -> list[types.ImageContent | types.TextContent]:
        chart = svc.render_frontier_chart(
            view=view,
            run_ids=run_ids,
            x_axis=x_axis,
            eval_suite_id=eval_suite_id,
            include_external_models=include_external_models,
            cpt_policy=cpt_policy,
            base_checkpoint=base_checkpoint,
        )
        meta = {
            "view": chart.view,
            "mime_type": chart.mime_type,
            "width_px": chart.width_px,
            "height_px": chart.height_px,
            "empty": chart.empty,
            "title": chart.title,
            "metadata": chart.metadata,
            "series": chart.series,
        }
        return [
            types.ImageContent(
                type="image",
                data=chart.png_base64,
                mime_type="image/png",
            ),
            types.TextContent(type="text", text=_json_text(meta)),
        ]

    # ------------------------------------------------------------------
    # Layer 2 — Targeted Analytical Drill-Downs
    # ------------------------------------------------------------------

    @server.tool(description="Multi-run alignment against the archived frontier surface.")
    def compare_runs(
        run_ids: list[str] | None = None,
        x_axis: Literal["direct_flops", "all_in_flops", "wallclock", "tokens", "step"] = "direct_flops",
        eval_suite_id: str | None = None,
        schedule_phase: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.compare_runs(
                run_ids=run_ids,
                x_axis=x_axis,
                eval_suite_id=eval_suite_id,
                schedule_phase=schedule_phase,
            )
        )

    @server.tool(description="Hardware, bandwidth, straggler, and cluster goodput profile.")
    def inspect_resource_profile(
        run_id: str,
        window: Literal["full", "last_15m", "step_range"] = "full",
        step_start: int | None = None,
        step_end: int | None = None,
        group_by: Literal["step", "node", "rank"] = "step",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_resource_profile(
                run_id,
                window=window,
                step_start=step_start,
                step_end=step_end,
                group_by=group_by,
            )
        )

    @server.tool(description="Serving throughput and PTQ quantization sensitivity summary.")
    def inspect_inference_ptq(
        run_id: str,
        serving_engine: str | None = None,
        context_len: int | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_inference_ptq(
                run_id,
                serving_engine=serving_engine,
                context_len=context_len,
            )
        )

    @server.tool(description="T0 custom kernel microbenchmark and numerical equivalence results.")
    def inspect_kernel_benchmark(
        run_id: str,
        kernel_name: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_kernel_benchmark(run_id, kernel_name=kernel_name)
        )

    @server.tool(description="FP8 / MXFP8 / NVFP4 precision health and shadow gap diagnostics.")
    def inspect_precision_health(
        run_id: str,
        step_range: list[int] | None = None,
        tensor_role: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_precision_health(
                run_id, step_range=step_range, tensor_role=tensor_role
            )
        )

    @server.tool(description="Weight-space spectral geometry, grokking signals, and interventions.")
    def inspect_weight_space(
        run_id: str,
        step_range: list[int] | None = None,
        layers: list[int] | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_weight_space(run_id, step_range=step_range, layers=layers)
        )

    @server.tool(description="Per-parameter-group optimizer dynamics and GNS diagnostics.")
    def inspect_optimizer_dynamics(
        run_id: str,
        step_range: list[int] | None = None,
        param_group: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.inspect_optimizer_dynamics(
                run_id, step_range=step_range, param_group=param_group
            )
        )

    @server.tool(description="Forensic drill-down for a specific loss/gradient/hardware anomaly.")
    def inspect_anomaly(run_id: str, step: int) -> list[types.TextContent]:
        return _text_block(svc.inspect_anomaly(run_id, step))

    @server.tool(description="Corpus mixture, quality, tokenizer, packing, and loss attribution.")
    def query_corpus(
        dataset_snapshot_id: str | None = None,
        run_id: str | None = None,
        breakdown: Literal["mixture", "quality", "tokenizer", "loss_attribution", "packing"] = "mixture",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.query_corpus(
                dataset_snapshot_id=dataset_snapshot_id,
                run_id=run_id,
                breakdown=breakdown,
            )
        )

    @server.tool(description="Archive-as-Baseline scaling, pruning, and promotion decision engine.")
    def evaluate_scaling_decision(run_id: str) -> list[types.TextContent]:
        return _text_block(svc.evaluate_scaling_decision(run_id))

    # ------------------------------------------------------------------
    # Layer 3 — Read-Only DuckDB SQL Escape Hatch
    # ------------------------------------------------------------------

    @server.tool(description="Read-only sandboxed DuckDB SQL over Parquet telemetry tables/views.")
    def query_metrics_sql(sql: str, limit: int | None = None) -> list[types.TextContent]:
        return _text_block(svc.query_metrics_sql(sql, limit=limit))

    # ------------------------------------------------------------------
    # Write, Archive CRUD, Continuity & Orchestration Tools
    # ------------------------------------------------------------------

    @server.tool(description="Create an experiment record with prior-art & duplicate checks.")
    def archive_create_experiment(
        idempotency_key: str,
        title: str,
        axis: str,
        hypothesis: str,
        minimal_diff_summary: str,
        base_git_sha: str,
        config_json: dict[str, Any],
        diff_categories: list[str] | None = None,
        thread_id: str | None = None,
        parent_experiment_id: str | None = None,
        baseline_anchor_id: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        changed_paths: list[str] | None = None,
        created_by: str = "operator",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.archive_create_experiment(
                idempotency_key=idempotency_key,
                title=title,
                axis=axis,
                hypothesis=hypothesis,
                minimal_diff_summary=minimal_diff_summary,
                base_git_sha=base_git_sha,
                config_json=config_json,
                diff_categories=diff_categories,
                thread_id=thread_id,
                parent_experiment_id=parent_experiment_id,
                baseline_anchor_id=baseline_anchor_id,
                quantitative_prediction=quantitative_prediction,
                changed_paths=changed_paths,
                created_by=created_by,
            )
        )

    @server.tool(description="Update mutable fields on an existing experiment record.")
    def archive_update_experiment(
        idempotency_key: str,
        experiment_id: str,
        title: str | None = None,
        hypothesis: str | None = None,
        quantitative_prediction: dict[str, Any] | None = None,
        human_notes: str | None = None,
        failure_mode_tags: list[str] | None = None,
        diagnosis: str | None = None,
        candidate_git_sha: str | None = None,
        git_patch_uri: str | None = None,
        is_confounded: bool | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.archive_update_experiment(
                idempotency_key=idempotency_key,
                experiment_id=experiment_id,
                title=title,
                hypothesis=hypothesis,
                quantitative_prediction=quantitative_prediction,
                human_notes=human_notes,
                failure_mode_tags=failure_mode_tags,
                diagnosis=diagnosis,
                candidate_git_sha=candidate_git_sha,
                git_patch_uri=git_patch_uri,
                is_confounded=is_confounded,
            )
        )

    @server.tool(description="Record the scientific verdict and diagnosis for an experiment.")
    def archive_record_verdict(
        idempotency_key: str,
        experiment_id: str,
        verdict: str,
        diagnosis: str,
        failure_mode_tags: list[str] | None = None,
        failed_scale_regime: str | None = None,
        force_override: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.archive_record_verdict(
                idempotency_key=idempotency_key,
                experiment_id=experiment_id,
                verdict=verdict,
                diagnosis=diagnosis,
                failure_mode_tags=failure_mode_tags,
                failed_scale_regime=failed_scale_regime,
                force_override=force_override,
            )
        )

    @server.tool(description="Log a raw runtime/dev error event with automatic fingerprinting.")
    def log_error_event(
        idempotency_key: str,
        phase: ErrorPhase,
        error_type: str,
        error_message: str,
        stack_trace: str | None = None,
        run_id: str | None = None,
        experiment_id: str | None = None,
        hardware_sku: str | None = None,
        git_sha: str | None = None,
        context_metrics_json: dict[str, Any] | None = None,
        raw_log_uri: str | None = None,
        auto_link_incident: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.log_error_event(
                idempotency_key=idempotency_key,
                phase=phase,
                error_type=error_type,
                error_message=error_message,
                stack_trace=stack_trace,
                run_id=run_id,
                experiment_id=experiment_id,
                hardware_sku=hardware_sku,
                git_sha=git_sha,
                context_metrics_json=context_metrics_json,
                raw_log_uri=raw_log_uri,
                auto_link_incident=auto_link_incident,
            )
        )

    @server.tool(description="Create or update an engineering incident in the knowledge base.")
    def upsert_incident(
        idempotency_key: str,
        title: str,
        category: str,
        symptoms_summary: str,
        severity: IncidentSeverity = "medium",
        status: str = "open",
        short_code: str | None = None,
        symptom_metrics_json: dict[str, Any] | None = None,
        exception_type: str | None = None,
        error_signature_regex: str | None = None,
        hardware_skus: list[str] | None = None,
        framework_backends: list[str] | None = None,
        affected_components: list[str] | None = None,
        first_seen_git_sha: str | None = None,
        investigation_notes: str | None = None,
        discovered_by: str = "operator",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.upsert_incident(
                idempotency_key=idempotency_key,
                title=title,
                category=category,
                symptoms_summary=symptoms_summary,
                severity=severity,
                status=status,
                short_code=short_code,
                symptom_metrics_json=symptom_metrics_json,
                exception_type=exception_type,
                error_signature_regex=error_signature_regex,
                hardware_skus=hardware_skus,
                framework_backends=framework_backends,
                affected_components=affected_components,
                first_seen_git_sha=first_seen_git_sha,
                investigation_notes=investigation_notes,
                discovered_by=discovered_by,
            )
        )

    @server.tool(description="Persist root cause, verified impact, and guard on an incident.")
    def resolve_incident(
        idempotency_key: str,
        incident_id: str,
        root_cause: str,
        resolution_summary: str,
        fixed_in_git_sha: str | None = None,
        fix_patch_uri: str | None = None,
        verified_impact_json: dict[str, Any] | None = None,
        prevention_guard: str | None = None,
        resolved_by: str = "operator",
        status: str = "resolved",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.resolve_incident(
                idempotency_key=idempotency_key,
                incident_id=incident_id,
                root_cause=root_cause,
                resolution_summary=resolution_summary,
                fixed_in_git_sha=fixed_in_git_sha,
                fix_patch_uri=fix_patch_uri,
                verified_impact_json=verified_impact_json,
                prevention_guard=prevention_guard,
                resolved_by=resolved_by,
                status=status,
            )
        )

    @server.tool(description="Append a structured continuity note to the operator journal.")
    def record_journal_entry(
        idempotency_key: str,
        session_id: str,
        action_type: str,
        summary: str,
        rationale: str,
        agent_role: str = "orchestrator",
        pending_followups: list[Any] | None = None,
        related_experiment_ids: list[str] | None = None,
        related_run_ids: list[str] | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.record_journal_entry(
                idempotency_key=idempotency_key,
                session_id=session_id,
                action_type=action_type,
                summary=summary,
                rationale=rationale,
                agent_role=agent_role,
                pending_followups=pending_followups,
                related_experiment_ids=related_experiment_ids,
                related_run_ids=related_run_ids,
            )
        )

    @server.tool(description="Static FLOP, VRAM, KV-cache, and roofline probe (no GPU job).")
    def run_zero_cost_probe(
        idempotency_key: str,
        n_active_non_embed_params: int,
        n_layers: int,
        d_attn: int,
        effective_context_len: int,
        n_total_params: int | None = None,
        tokens_seen: int = 0,
        precision: str = "bf16",
        optimizer_state_bytes_per_param: float = 8.0,
        loop_recurrence_factor: float = 1.0,
        router_flops_per_token: float = 0.0,
        mtp_flops_per_token: float = 0.0,
        optimizer_flops_per_token: float = 0.0,
        peak_tflops: float = 989.0,
        hbm_bw_gbps: float = 3350.0,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.run_zero_cost_probe(
                idempotency_key=idempotency_key,
                n_active_non_embed_params=n_active_non_embed_params,
                n_layers=n_layers,
                d_attn=d_attn,
                effective_context_len=effective_context_len,
                n_total_params=n_total_params,
                tokens_seen=tokens_seen,
                precision=precision,
                optimizer_state_bytes_per_param=optimizer_state_bytes_per_param,
                loop_recurrence_factor=loop_recurrence_factor,
                router_flops_per_token=router_flops_per_token,
                mtp_flops_per_token=mtp_flops_per_token,
                optimizer_flops_per_token=optimizer_flops_per_token,
                peak_tflops=peak_tflops,
                hbm_bw_gbps=hbm_bw_gbps,
            )
        )

    @server.tool(description="Queue a candidate run with Zone C blocking and auto-provenance.")
    def submit_experiment(
        idempotency_key: str,
        experiment_id: str,
        fingerprint_hash: str,
        dataset_snapshot_id: str,
        tier: str,
        n_active_params: int,
        n_total_params: int,
        target_tokens: int,
        changed_paths: list[str] | None = None,
        runner_adapter: str | None = None,
        hardware_sku: str | None = None,
        schedule_phase: str = "decayed",
        config_json: dict[str, Any] | None = None,
        run_id: str | None = None,
        session_id: str = "mcp-session",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.submit_experiment(
                idempotency_key=idempotency_key,
                experiment_id=experiment_id,
                fingerprint_hash=fingerprint_hash,
                dataset_snapshot_id=dataset_snapshot_id,
                tier=tier,
                n_active_params=n_active_params,
                n_total_params=n_total_params,
                target_tokens=target_tokens,
                changed_paths=changed_paths,
                runner_adapter=runner_adapter,
                hardware_sku=hardware_sku,
                schedule_phase=schedule_phase,
                config_json=config_json,
                run_id=run_id,
                session_id=session_id,
            )
        )

    @server.tool(description="Send an in-flight steering command over FileSteeringChannel.")
    def steer_run(
        idempotency_key: str,
        run_id: str,
        action: str,
        payload: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
        rationale: str = "Issued via MCP steer_run.",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.steer_run(
                idempotency_key=idempotency_key,
                run_id=run_id,
                action=action,
                payload=payload,
                session_id=session_id,
                rationale=rationale,
            )
        )

    @server.tool(description="Record an adversarial Skeptic audit review before promotion.")
    def submit_skeptic_review(
        idempotency_key: str,
        run_id: str,
        experiment_id: str,
        verdict: Literal["approve_promotion", "request_follow_up", "reject_confounded"],
        checks_json: dict[str, Any],
        summary: str,
        objections: list[str] | None = None,
        operator_version_id: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.submit_skeptic_review(
                idempotency_key=idempotency_key,
                run_id=run_id,
                experiment_id=experiment_id,
                verdict=verdict,
                checks_json=checks_json,
                summary=summary,
                objections=objections,
                operator_version_id=operator_version_id,
            )
        )

    @server.tool(description="Query distilled external literature feed for ideation.")
    def query_literature_feed(
        source_kind: str | None = None,
        axis_tag: str | None = None,
        unprocessed_only: bool = False,
        limit: int = 20,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.query_literature_feed(
                source_kind=source_kind,
                axis_tag=axis_tag,
                unprocessed_only=unprocessed_only,
                limit=limit,
            )
        )

    @server.tool(description="List configured compute connector pools and live cluster nodes.")
    def list_compute_connectors() -> list[types.TextContent]:
        return _text_block(svc.list_compute_connectors())

    @server.tool(description="List configured model providers, role routing, and live status.")
    def list_model_providers() -> list[types.TextContent]:
        return _text_block(svc.list_model_providers())

    @server.tool(description="Request frontier promotion (checks Skeptic approval; read-only frontier).")
    def request_promotion(
        idempotency_key: str,
        run_id: str,
        summary: str,
        evidence_json: dict[str, Any] | None = None,
        session_id: str = "mcp-session",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.request_promotion(
                idempotency_key=idempotency_key,
                run_id=run_id,
                summary=summary,
                evidence_json=evidence_json,
                session_id=session_id,
            )
        )

    @server.tool(
        description="Auto-ingest training logs, JSON/JSONL, YAML, TOML, CSV, or remote S3 run logs into archive, Parquet telemetry, and incidents."
    )
    def auto_ingest_artifacts(
        idempotency_key: str,
        files: list[dict[str, Any]] | None = None,
        scan_path: str | None = None,
        scan_s3: bool = False,
        s3_prefix: str = "runs/",
        sync_error_events: bool = True,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        axis: str | None = None,
        dry_run: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.auto_ingest_artifacts(
                idempotency_key=idempotency_key,
                files=files,
                scan_path=scan_path,
                scan_s3=scan_s3,
                s3_prefix=s3_prefix,
                sync_error_events=sync_error_events,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                axis=axis,
                dry_run=dry_run,
            )
        )

    @server.tool(
        description="Summarize or export labelled trainable RSI datasets (positive, negative, incidents, DPO, SFT, raw; excludes sealed_audit)."
    )
    def export_rsi_dataset(
        output_path: str | None = None,
        fmt: Literal["zip", "jsonl", "sft", "dpo"] = "zip",
        include_positive: bool = True,
        include_negative: bool = True,
        include_neutral: bool = True,
        include_raw: bool = True,
        axis: str | None = None,
        max_raw_rows_per_table: int = 5000,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.export_rsi_dataset(
                output_path=output_path,
                fmt=fmt,
                include_positive=include_positive,
                include_negative=include_negative,
                include_neutral=include_neutral,
                include_raw=include_raw,
                axis=axis,
                max_raw_rows_per_table=max_raw_rows_per_table,
            )
        )

    # ------------------------------------------------------------------
    # Idea Inbox & Research Threads
    # ------------------------------------------------------------------

    @server.tool(description="Enqueue a candidate research idea with optional prior-art check.")
    def enqueue_idea(
        idempotency_key: str,
        title: str,
        description: str,
        axis: str | None = None,
        priority: int = 50,
        source: str = "agent",
        check_prior_art: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.enqueue_idea(
                idempotency_key=idempotency_key,
                title=title,
                description=description,
                axis=axis,
                priority=priority,
                source=source,
                check_prior_art=check_prior_art,
            )
        )

    @server.tool(description="List queued or processed ideas from the idea inbox.")
    def list_ideas(
        status: str | None = None,
        axis: str | None = None,
        limit: int = 50,
    ) -> list[types.TextContent]:
        return _text_block(svc.list_ideas(status=status, axis=axis, limit=limit))

    @server.tool(description="Update lifecycle status, spawned experiment, or prior-art report on an inbox idea.")
    def update_idea_status(
        idempotency_key: str,
        idea_id: str,
        status: str,
        spawned_experiment_id: str | None = None,
        prior_art_report: dict[str, Any] | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.update_idea_status(
                idempotency_key=idempotency_key,
                idea_id=idea_id,
                status=status,
                spawned_experiment_id=spawned_experiment_id,
                prior_art_report=prior_art_report,
            )
        )

    @server.tool(description="Create a persistent research thread for tracking multi-run hypotheses.")
    def create_research_thread(
        idempotency_key: str,
        title: str,
        axis: str,
        goal_description: str,
        status: str = "active",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.create_research_thread(
                idempotency_key=idempotency_key,
                title=title,
                axis=axis,
                goal_description=goal_description,
                status=status,
            )
        )

    @server.tool(description="List persistent research threads filtered by status or axis.")
    def list_research_threads(
        status: str | None = None,
        axis: str | None = None,
        limit: int = 50,
    ) -> list[types.TextContent]:
        return _text_block(svc.list_research_threads(status=status, axis=axis, limit=limit))

    @server.tool(description="Detect diminishing-returns research threads and measure axis exploration entropy.")
    def check_thread_saturation(
        zero_gain_threshold: float = 1.02,
        streak_limit: int = 3,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_thread_saturation(
                zero_gain_threshold=zero_gain_threshold,
                streak_limit=streak_limit,
            )
        )

    # ------------------------------------------------------------------
    # Headroom, Budget, Pool, Preflight & Run Lifecycle
    # ------------------------------------------------------------------

    @server.tool(description="Compute cross-arena headroom attribution across all 6 optimization arenas.")
    def get_headroom_attribution(run_id: str | None = None) -> list[types.TextContent]:
        return _text_block(svc.get_headroom_attribution(run_id=run_id))

    @server.tool(description="Inspect budget envelope, cluster node pool summary, and optional tier routing decision.")
    def get_budget_and_pool_status(
        requested_gpu_hours: float = 0.0,
        requested_arms: int = 0,
        tier: str | None = None,
        requested_gpus: int = 1,
        preferred_hardware_sku: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.get_budget_and_pool_status(
                requested_gpu_hours=requested_gpu_hours,
                requested_arms=requested_arms,
                tier=tier,
                requested_gpus=requested_gpus,
                preferred_hardware_sku=preferred_hardware_sku,
            )
        )

    @server.tool(description="List archived runs ordered newest-first with optional filters.")
    def list_runs(
        experiment_id: str | None = None,
        status: str | None = None,
        tier: str | None = None,
        limit: int = 50,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.list_runs(
                experiment_id=experiment_id,
                status=status,
                tier=tier,
                limit=limit,
            )
        )

    @server.tool(description="Update mutable summary, compute accounting, and outcome fields on a run.")
    def update_run_summary(
        idempotency_key: str,
        run_id: str,
        status: str | None = None,
        exit_classification: str | None = None,
        exit_reason: str | None = None,
        realized_tokens: int | None = None,
        direct_flops: float | None = None,
        all_in_flops: float | None = None,
        wallclock_gpu_hours: float | None = None,
        final_uncheatable_bpb: float | None = None,
        final_monorepo_pretrain_log_ppl: float | None = None,
        final_monorepo_eval_log_ppl: float | None = None,
        m_flop: float | None = None,
        m_wallclock: float | None = None,
        checkpoint_uri: str | None = None,
        checkpoint_sha256: str | None = None,
        hardware_validity_flag: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.update_run_summary(
                idempotency_key=idempotency_key,
                run_id=run_id,
                status=status,
                exit_classification=exit_classification,
                exit_reason=exit_reason,
                realized_tokens=realized_tokens,
                direct_flops=direct_flops,
                all_in_flops=all_in_flops,
                wallclock_gpu_hours=wallclock_gpu_hours,
                final_uncheatable_bpb=final_uncheatable_bpb,
                final_monorepo_pretrain_log_ppl=final_monorepo_pretrain_log_ppl,
                final_monorepo_eval_log_ppl=final_monorepo_eval_log_ppl,
                m_flop=m_flop,
                m_wallclock=m_wallclock,
                checkpoint_uri=checkpoint_uri,
                checkpoint_sha256=checkpoint_sha256,
                hardware_validity_flag=hardware_validity_flag,
            )
        )

    @server.tool(description="Register or update a compute cluster node for heterogeneous pool routing.")
    def register_cluster_node(
        idempotency_key: str,
        node_id: str,
        connector_kind: str,
        dispatch_mode: str,
        hardware_sku: str,
        total_gpus: int,
        free_gpus: int | None = None,
        allowed_tiers: list[str] | None = None,
        gpu_cost_per_hour_usd: float | None = None,
        free_disk_gb: float | None = None,
        health_status: str = "healthy",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.register_cluster_node(
                idempotency_key=idempotency_key,
                node_id=node_id,
                connector_kind=connector_kind,
                dispatch_mode=dispatch_mode,
                hardware_sku=hardware_sku,
                total_gpus=total_gpus,
                free_gpus=free_gpus,
                allowed_tiers=allowed_tiers,
                gpu_cost_per_hour_usd=gpu_cost_per_hour_usd,
                free_disk_gb=free_disk_gb,
                health_status=health_status,
            )
        )

    @server.tool(description="Check whether an environment fingerprint requires a shared calibration canary.")
    def check_calibration_canary(
        fingerprint_hash: str,
        hardware_sku: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_calibration_canary(
                fingerprint_hash=fingerprint_hash,
                hardware_sku=hardware_sku,
            )
        )

    @server.tool(description="Classify changed paths under Three-Zone governance and return preflight/lane plan.")
    def check_code_zone_and_preflight(
        changed_paths: list[str],
        tier: str | None = None,
        has_kernel_changes: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_code_zone_and_preflight(
                changed_paths=changed_paths,
                tier=tier,
                has_kernel_changes=has_kernel_changes,
            )
        )

    # ------------------------------------------------------------------
    # Surrogate Meta-Model, Sweeps & WSD Forks
    # ------------------------------------------------------------------

    @server.tool(description="Predict expected M_FLOP, MFU, stability, and Expected Improvement via archive surrogate.")
    def predict_with_surrogate(
        axis: str,
        direct_flops: float,
        n_active_params: int,
        config_features: dict[str, float] | None = None,
        incumbent_best_m_flop: float | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.predict_with_surrogate(
                axis=axis,
                direct_flops=direct_flops,
                n_active_params=n_active_params,
                config_features=config_features,
                incumbent_best_m_flop=incumbent_best_m_flop,
            )
        )

    @server.tool(description="Plan and persist a budget-capped BO/ASHA hyperparameter sweep.")
    def plan_sweep(
        idempotency_key: str,
        experiment_id: str,
        dimensions: list[dict[str, Any]],
        n_arms: int = 6,
        min_resource: float = 100000.0,
        max_resource: float = 900000.0,
        reduction_factor: int = 3,
        tier: str = "opt_lr_sweep",
        fingerprint_hash: str | None = None,
        dataset_snapshot_id: str | None = None,
        n_active_params: int = 10000000,
        n_total_params: int | None = None,
        budget_cap_gpu_hours: float | None = None,
        use_surrogate: bool = True,
        enqueue_runs: bool = True,
        seed: int = 42,
        title: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.plan_sweep(
                idempotency_key=idempotency_key,
                experiment_id=experiment_id,
                dimensions=dimensions,
                n_arms=n_arms,
                min_resource=min_resource,
                max_resource=max_resource,
                reduction_factor=reduction_factor,
                tier=tier,
                fingerprint_hash=fingerprint_hash,
                dataset_snapshot_id=dataset_snapshot_id,
                n_active_params=n_active_params,
                n_total_params=n_total_params,
                budget_cap_gpu_hours=budget_cap_gpu_hours,
                use_surrogate=use_surrogate,
                enqueue_runs=enqueue_runs,
                seed=seed,
                title=title,
            )
        )

    @server.tool(description="List persisted BO/ASHA hyperparameter sweeps.")
    def list_sweeps(status: str | None = None) -> list[types.TextContent]:
        return _text_block(svc.list_sweeps(status=status))

    @server.tool(description="Advance an active BO/ASHA sweep with observations and optional PRUNE steering.")
    def advance_sweep(
        idempotency_key: str,
        sweep_id: str,
        observations: dict[str, list[float]] | None = None,
        issue_prune_commands: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.advance_sweep(
                idempotency_key=idempotency_key,
                sweep_id=sweep_id,
                observations=observations,
                issue_prune_commands=issue_prune_commands,
            )
        )

    @server.tool(description="Plan a WSD cooldown evaluation fork and optionally trigger it over FileSteeringChannel.")
    def plan_wsd_cooldown_fork(
        idempotency_key: str,
        parent_run_id: str,
        fork_step: int,
        checkpoint_uri: str,
        total_trunk_tokens: int,
        cooldown_frac: float = 0.12,
        decay_schedule: str = "linear",
        trigger_steering: bool = False,
        session_id: str = "mcp-session",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.plan_wsd_cooldown_fork(
                idempotency_key=idempotency_key,
                parent_run_id=parent_run_id,
                fork_step=fork_step,
                checkpoint_uri=checkpoint_uri,
                total_trunk_tokens=total_trunk_tokens,
                cooldown_frac=cooldown_frac,
                decay_schedule=decay_schedule,
                trigger_steering=trigger_steering,
                session_id=session_id,
            )
        )

    # ------------------------------------------------------------------
    # Autopilot, Daemon, Skeptic, Literature, Drift & Second-Order RSI
    # ------------------------------------------------------------------

    @server.tool(description="Run a single ReishiDaemon tick under MCP_OPERATOR isolation (promotions create ApprovalRequests).")
    def run_daemon_tick(
        idempotency_key: str,
        enable_autopilot: bool = False,
        auto_dispatch_queued_runs: bool = False,
        auto_advance_sweeps: bool = False,
        auto_promote_winners: bool = False,
        enable_literature_sync: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.run_daemon_tick(
                idempotency_key=idempotency_key,
                enable_autopilot=enable_autopilot,
                auto_dispatch_queued_runs=auto_dispatch_queued_runs,
                auto_advance_sweeps=auto_advance_sweeps,
                auto_promote_winners=auto_promote_winners,
                enable_literature_sync=enable_literature_sync,
            )
        )

    @server.tool(description="Execute one autonomous Architect -> Prior-Art Gate -> Archive proposal cycle.")
    def run_autopilot_cycle(
        idempotency_key: str,
        base_git_sha: str = "0" * 40,
        session_id: str = "mcp-autopilot",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.run_autopilot_cycle(
                idempotency_key=idempotency_key,
                base_git_sha=base_git_sha,
                session_id=session_id,
            )
        )

    @server.tool(description="Run the adversarial Skeptic audit checks on a candidate run and persist the review.")
    def run_skeptic_audit(
        idempotency_key: str,
        run_id: str,
        min_sqnr_db: float = 18.0,
        use_llm_review: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.run_skeptic_audit(
                idempotency_key=idempotency_key,
                run_id=run_id,
                min_sqnr_db=min_sqnr_db,
                use_llm_review=use_llm_review,
            )
        )

    @server.tool(description="Fetch, distill, and persist external arXiv literature into the feed and idea inbox.")
    def sync_literature_feed(
        idempotency_key: str,
        queries: list[str] | None = None,
        max_results_per_query: int = 10,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.sync_literature_feed(
                idempotency_key=idempotency_key,
                queries=queries,
                max_results_per_query=max_results_per_query,
            )
        )

    @server.tool(
        description=(
            "Search live arXiv (and optionally Hugging Face Daily Papers) for academic ML papers "
            "focused on compute multipliers (fewer FLOPs / higher value per FLOP, optimizers, "
            "attention/SSM, FP8/FP4, kernels, data curation) or exact arXiv IDs. Extracts mechanism "
            "tags and quantitative FLOPs/efficiency claims and caches results for dataset export."
        )
    )
    def search_arxiv_papers(
        query: str = "",
        focus: ArxivFocusPreset | None = "compute_multipliers",
        categories: list[str] | None = None,
        arxiv_ids: list[str] | None = None,
        include_hf_daily: bool = False,
        max_results: int = 10,
        sort_by: ArxivSortBy = "relevance",
        min_multiplier_score: float = 0.0,
        persist: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.search_arxiv_papers(
                query=query,
                focus=focus,
                categories=categories,
                arxiv_ids=arxiv_ids,
                include_hf_daily=include_hf_daily,
                max_results=max_results,
                sort_by=sort_by,
                min_multiplier_score=min_multiplier_score,
                persist=persist,
            )
        )

    @server.tool(
        description=(
            "Fetch full arXiv paper metadata, compute-multiplier signals, and extracted ar5iv "
            "Method/Scaling/Experiments sections for a specific arXiv ID or paper_id."
        )
    )
    def fetch_arxiv_paper_details(
        paper_id_or_arxiv_id: str,
        fetch_sections: bool = True,
        persist: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.fetch_arxiv_paper_details(
                paper_id_or_arxiv_id,
                fetch_sections=fetch_sections,
                persist=persist,
            )
        )

    @server.tool(
        description=(
            "Rank ingested (and optionally freshly fetched) arXiv papers by compute-multiplier "
            "potential, alignment with current lab headroom bottlenecks and open incidents, and "
            "novelty against the Research Archive prior-art index."
        )
    )
    def recommend_from_literature(
        goal: str = "",
        focus: ArxivFocusPreset | None = "compute_multipliers",
        target_axis: str | None = None,
        include_live_search: bool = False,
        max_live_results: int = 10,
        top_k: int = 8,
        persist: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.recommend_from_literature(
                goal=goal,
                focus=focus,
                target_axis=target_axis,
                include_live_search=include_live_search,
                max_live_results=max_live_results,
                top_k=top_k,
                persist=persist,
            )
        )

    @server.tool(
        description=(
            "Synthesize novel cross-paper combinations (Paper A x Paper B) and Paper x Confirmed "
            "Archive Experiment proposals targeting multiplicative compute efficiency, with explicit "
            "interaction risks, prior-art checks, and optional queueing into idea_inbox."
        )
    )
    def synthesize_paper_combo(
        idempotency_key: str,
        paper_ids: list[str] | None = None,
        goal: str = "",
        target_axes: list[str] | None = None,
        combine_with_archive: bool = True,
        max_combos: int = 4,
        use_llm: bool = False,
        enqueue_to_inbox: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.synthesize_paper_combo(
                idempotency_key=idempotency_key,
                paper_ids=paper_ids,
                goal=goal,
                target_axes=target_axes,
                combine_with_archive=combine_with_archive,
                max_combos=max_combos,
                use_llm=use_llm,
                enqueue_to_inbox=enqueue_to_inbox,
            )
        )

    @server.tool(description="Evaluate Anti-Goodhart proxy-to-downstream transfer drift and optionally persist alerts.")
    def check_transfer_drift(
        idempotency_key: str,
        proxy_values: list[float],
        downstream_values: list[float],
        proxy_metric: str = "uncheatable_bpb",
        downstream_suite: str = "exec_code_math_v1",
        lower_proxy_means_higher_downstream: bool = True,
        min_abs_spearman: float = 0.60,
        frontier_run_id: str | None = None,
        persist: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_transfer_drift(
                idempotency_key=idempotency_key,
                proxy_values=proxy_values,
                downstream_values=downstream_values,
                proxy_metric=proxy_metric,
                downstream_suite=downstream_suite,
                lower_proxy_means_higher_downstream=lower_proxy_means_higher_downstream,
                min_abs_spearman=min_abs_spearman,
                frontier_run_id=frontier_run_id,
                persist=persist,
            )
        )

    @server.tool(description="Evaluate second-order RSI operator metrics from archive history.")
    def evaluate_operator_metrics(
        idempotency_key: str,
        operator_version_id: str,
        created_by_filter: str | None = None,
        api_cost_usd: float = 0.0,
        persist: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.evaluate_operator_metrics(
                idempotency_key=idempotency_key,
                operator_version_id=operator_version_id,
                created_by_filter=created_by_filter,
                api_cost_usd=api_cost_usd,
                persist=persist,
            )
        )

    # ------------------------------------------------------------------
    # Telemetry Lifecycle Control
    # ------------------------------------------------------------------

    @server.tool(description="Invalidate and/or refresh the DuckDB Parquet telemetry cache and report lifecycle stats.")
    def refresh_telemetry_cache(force: bool = True) -> list[types.TextContent]:
        return _text_block(svc.refresh_telemetry_cache(force=force))

    # ------------------------------------------------------------------
    # Google Colab CLI Runtime, SSH ProxyCommand & Notebook Control
    # ------------------------------------------------------------------

    @server.tool(
        description="Inspect Google Colab CLI installation, OAuth/ADC authentication state, keychain status, and compute unit quota."
    )
    def colab_auth_status(include_usage: bool = True) -> list[types.TextContent]:
        return _text_block(svc.colab_auth_status(include_usage=include_usage))

    @server.tool(
        description="Provision a Google Colab session (CPU/GPU/TPU), configure OpenSSH ProxyCommand, create a live .ipynb mirror, bootstrap the ReiShI export bridge, and register the ClusterNode."
    )
    def colab_start_session(
        idempotency_key: str,
        session_name: str,
        gpu: str | None = None,
        tpu: str | None = None,
        high_mem: bool = False,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-colab",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.colab_start_session(
                idempotency_key=idempotency_key,
                session_name=session_name,
                gpu=gpu,
                tpu=tpu,
                high_mem=high_mem,
                experiment_id=experiment_id,
                run_id=run_id,
                configure_ssh=configure_ssh,
                bootstrap_export_cell=bootstrap_export_cell,
                create_notebook=create_notebook,
                session_id=session_id,
            )
        )

    @server.tool(
        description="List active Google Colab sessions enriched with ReiShI Notebook IDs, OpenSSH aliases, ClusterNode metadata, and quota usage."
    )
    def colab_list_sessions() -> list[types.TextContent]:
        return _text_block(svc.colab_list_sessions())

    @server.tool(
        description="Execute Python code on a running Google Colab kernel, auto-ingest telemetry/incidents, refresh DuckDB cache, and mirror output to the session .ipynb."
    )
    def colab_run_cell(
        idempotency_key: str,
        session_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 120.0,
        env: dict[str, str] | None = None,
        capture_image: bool = False,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.ImageContent | types.TextContent]:
        payload = svc.colab_run_cell(
            idempotency_key=idempotency_key,
            session_name=session_name,
            code=code,
            notebook_id=notebook_id,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            ingest_logs=ingest_logs,
            append_to_notebook=append_to_notebook,
        )
        blocks: list[types.ImageContent | types.TextContent] = []
        img_b64 = payload.get("image_png_base64")
        if isinstance(img_b64, str) and img_b64:
            blocks.append(
                types.ImageContent(
                    type="image",
                    data=img_b64,
                    mime_type="image/png",
                )
            )
            payload = {
                **payload,
                "image_png_base64": f"<image_content:{len(img_b64)}_base64_chars>",
            }
        blocks.append(types.TextContent(type="text", text=_json_text(payload)))
        return blocks

    @server.tool(
        description="Execute a non-interactive one-shot shell command on a Google Colab session over SSH (with automatic kernel fallback), auto-ingest logs, and mirror to .ipynb."
    )
    def colab_ssh_exec(
        idempotency_key: str,
        session_name: str,
        command: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 120.0,
        fallback_to_kernel: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.colab_ssh_exec(
                idempotency_key=idempotency_key,
                session_name=session_name,
                command=command,
                notebook_id=notebook_id,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                timeout_sec=timeout_sec,
                fallback_to_kernel=fallback_to_kernel,
                ingest_logs=ingest_logs,
                append_to_notebook=append_to_notebook,
            )
        )

    @server.tool(
        description="Upload or download files and directories between the local workspace and a Google Colab session."
    )
    def colab_sync_files(
        idempotency_key: str,
        session_name: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.colab_sync_files(
                idempotency_key=idempotency_key,
                session_name=session_name,
                direction=direction,
                local_path=local_path,
                remote_path=remote_path,
            )
        )

    @server.tool(
        description="Stop a Google Colab session (cleaning up ~/.ssh/config and marking its ClusterNode offline) or restart only its Python kernel."
    )
    def colab_stop_session(
        idempotency_key: str,
        session_name: str,
        restart_only: bool = False,
        remove_ssh_config: bool = True,
        session_id: str = "mcp-colab",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.colab_stop_session(
                idempotency_key=idempotency_key,
                session_name=session_name,
                restart_only=restart_only,
                remove_ssh_config=remove_ssh_config,
                session_id=session_id,
            )
        )

    # ------------------------------------------------------------------
    # Tailscale / OpenSSH Remote Accelerator & Persistent Notebook Hosts
    # ------------------------------------------------------------------

    @server.tool(
        description="Probe live hardware, RAM, disk, Docker, and Tenstorrent/NVIDIA accelerator telemetry over Tailscale/OpenSSH and register ClusterNodes."
    )
    def remote_host_probe(
        host_id: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(svc.remote_host_probe(host_id=host_id))

    @server.tool(
        description="List configured Tailscale/OpenSSH hosts and active persistent remote notebook sessions enriched with ReiShI Notebook IDs."
    )
    def remote_host_list_sessions(
        host_id: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(svc.remote_host_list_sessions(host_id=host_id))

    @server.tool(
        description="Start a persistent Colab-style Python kernel (host or Docker container) on a Tailscale/OpenSSH host, bootstrap the ReiShI export bridge, create a live .ipynb mirror, and register the ClusterNode."
    )
    def remote_host_start_session(
        idempotency_key: str,
        host_id: str,
        session_name: str,
        runtime_mode: Literal["auto", "host", "docker"] = "auto",
        docker_image: str | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-remote-ssh",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.remote_host_start_session(
                idempotency_key=idempotency_key,
                host_id=host_id,
                session_name=session_name,
                runtime_mode=runtime_mode,
                docker_image=docker_image,
                experiment_id=experiment_id,
                run_id=run_id,
                bootstrap_export_cell=bootstrap_export_cell,
                create_notebook=create_notebook,
                session_id=session_id,
            )
        )

    @server.tool(
        description="Execute Python code on a persistent remote SSH/Docker kernel, capture matplotlib PNGs, auto-ingest telemetry/incidents, refresh DuckDB cache, and mirror output to the session .ipynb."
    )
    def remote_host_run_cell(
        idempotency_key: str,
        host_id: str,
        session_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        env: dict[str, str] | None = None,
        capture_image: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.ImageContent | types.TextContent]:
        payload = svc.remote_host_run_cell(
            idempotency_key=idempotency_key,
            host_id=host_id,
            session_name=session_name,
            code=code,
            notebook_id=notebook_id,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            ingest_logs=ingest_logs,
            append_to_notebook=append_to_notebook,
        )
        blocks: list[types.ImageContent | types.TextContent] = []
        img_b64 = payload.get("image_png_base64")
        if isinstance(img_b64, str) and img_b64:
            blocks.append(
                types.ImageContent(
                    type="image",
                    data=img_b64,
                    mime_type="image/png",
                )
            )
            payload = {
                **payload,
                "image_png_base64": f"<image_content:{len(img_b64)}_base64_chars>",
            }
        blocks.append(types.TextContent(type="text", text=_json_text(payload)))
        return blocks

    @server.tool(
        description="Execute a non-interactive shell/training command over Tailscale/OpenSSH (or inside the active Docker container), auto-ingest telemetry/incidents, refresh DuckDB cache, and mirror to .ipynb."
    )
    def remote_host_ssh_exec(
        idempotency_key: str,
        host_id: str,
        session_name: str,
        command: str,
        in_container: bool | None = None,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.remote_host_ssh_exec(
                idempotency_key=idempotency_key,
                host_id=host_id,
                session_name=session_name,
                command=command,
                in_container=in_container,
                notebook_id=notebook_id,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                timeout_sec=timeout_sec,
                ingest_logs=ingest_logs,
                append_to_notebook=append_to_notebook,
            )
        )

    @server.tool(
        description="Upload or download files and directories between the local workspace and a Tailscale/OpenSSH remote host via scp."
    )
    def remote_host_sync_files(
        idempotency_key: str,
        host_id: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.remote_host_sync_files(
                idempotency_key=idempotency_key,
                host_id=host_id,
                direction=direction,
                local_path=local_path,
                remote_path=remote_path,
            )
        )

    @server.tool(
        description="Stop a persistent remote SSH/Docker session (removing any Docker container and kernel state) or restart only its Python kernel."
    )
    def remote_host_stop_session(
        idempotency_key: str,
        host_id: str,
        session_name: str,
        restart_only: bool = False,
        session_id: str = "mcp-remote-ssh",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.remote_host_stop_session(
                idempotency_key=idempotency_key,
                host_id=host_id,
                session_name=session_name,
                restart_only=restart_only,
                session_id=session_id,
            )
        )

    # ------------------------------------------------------------------
    # Lightning.ai Studio CLI, OpenSSH & Persistent Notebook Kernel Control
    # ------------------------------------------------------------------

    @server.tool(
        description="Inspect Lightning AI CLI installation, OAuth/keychain or API-key authentication state, and active teamspace."
    )
    def lightning_auth_status() -> list[types.TextContent]:
        return _text_block(svc.lightning_auth_status())

    @server.tool(
        description="List Lightning AI Studios enriched with ReiShI Notebook IDs, OpenSSH aliases, and machine status."
    )
    def lightning_list_studios(
        teamspace: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(svc.lightning_list_studios(teamspace=teamspace))

    @server.tool(
        description="Create/start a Lightning AI Studio (CPU/T4/L4/L40S/A100/H100/H200/B200), configure OpenSSH, boot a persistent Python kernel, bootstrap the ReiShI export bridge, create a live .ipynb mirror, and register the ClusterNode."
    )
    def lightning_start_studio(
        idempotency_key: str,
        studio_name: str,
        machine: str | None = None,
        teamspace: str | None = None,
        interruptible: bool | None = None,
        experiment_id: str | None = None,
        run_id: str | None = None,
        configure_ssh: bool | None = None,
        bootstrap_export_cell: bool = True,
        create_notebook: bool = True,
        session_id: str = "mcp-lightning",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.lightning_start_studio(
                idempotency_key=idempotency_key,
                studio_name=studio_name,
                machine=machine,
                teamspace=teamspace,
                interruptible=interruptible,
                experiment_id=experiment_id,
                run_id=run_id,
                configure_ssh=configure_ssh,
                bootstrap_export_cell=bootstrap_export_cell,
                create_notebook=create_notebook,
                session_id=session_id,
            )
        )

    @server.tool(
        description="Hot-switch a running Lightning AI Studio to a new machine SKU (e.g., CPU -> L4 / H100 / B200), redeploy the persistent kernel, and update its ClusterNode."
    )
    def lightning_switch_machine(
        idempotency_key: str,
        studio_name: str,
        machine: str,
        interruptible: bool = False,
        session_id: str = "mcp-lightning",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.lightning_switch_machine(
                idempotency_key=idempotency_key,
                studio_name=studio_name,
                machine=machine,
                interruptible=interruptible,
                session_id=session_id,
            )
        )

    @server.tool(
        description="Execute Python code on a Lightning AI Studio persistent kernel, capture matplotlib PNGs, auto-ingest telemetry/incidents, refresh DuckDB cache, and mirror output to the Studio .ipynb."
    )
    def lightning_run_cell(
        idempotency_key: str,
        studio_name: str,
        code: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        env: dict[str, str] | None = None,
        capture_image: bool = True,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.ImageContent | types.TextContent]:
        payload = svc.lightning_run_cell(
            idempotency_key=idempotency_key,
            studio_name=studio_name,
            code=code,
            notebook_id=notebook_id,
            run_id=run_id,
            eval_suite_id=eval_suite_id,
            timeout_sec=timeout_sec,
            env=env,
            capture_image=capture_image,
            ingest_logs=ingest_logs,
            append_to_notebook=append_to_notebook,
        )
        blocks: list[types.ImageContent | types.TextContent] = []
        img_b64 = payload.get("image_png_base64")
        if isinstance(img_b64, str) and img_b64:
            blocks.append(
                types.ImageContent(
                    type="image",
                    data=img_b64,
                    mime_type="image/png",
                )
            )
            payload = {
                **payload,
                "image_png_base64": f"<image_content:{len(img_b64)}_base64_chars>",
            }
        blocks.append(types.TextContent(type="text", text=_json_text(payload)))
        return blocks

    @server.tool(
        description="Execute a non-interactive shell or training command on a Lightning AI Studio, auto-ingest telemetry/incidents, refresh DuckDB cache, and mirror to .ipynb."
    )
    def lightning_exec(
        idempotency_key: str,
        studio_name: str,
        command: str,
        notebook_id: str | None = None,
        run_id: str | None = None,
        eval_suite_id: str | None = None,
        timeout_sec: float = 300.0,
        ingest_logs: bool | None = None,
        append_to_notebook: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.lightning_exec(
                idempotency_key=idempotency_key,
                studio_name=studio_name,
                command=command,
                notebook_id=notebook_id,
                run_id=run_id,
                eval_suite_id=eval_suite_id,
                timeout_sec=timeout_sec,
                ingest_logs=ingest_logs,
                append_to_notebook=append_to_notebook,
            )
        )

    @server.tool(
        description="Upload or download files and directories between the local workspace and a Lightning AI Studio."
    )
    def lightning_sync_files(
        idempotency_key: str,
        studio_name: str,
        direction: Literal["upload", "download"],
        local_path: str,
        remote_path: str,
        teamspace: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.lightning_sync_files(
                idempotency_key=idempotency_key,
                studio_name=studio_name,
                direction=direction,
                local_path=local_path,
                remote_path=remote_path,
                teamspace=teamspace,
            )
        )

    @server.tool(
        description="Stop (sleep) a Lightning AI Studio (cleaning up ~/.ssh/config and marking its ClusterNode offline) or restart only its persistent Python kernel."
    )
    def lightning_stop_studio(
        idempotency_key: str,
        studio_name: str,
        restart_only: bool = False,
        remove_ssh_config: bool = True,
        session_id: str = "mcp-lightning",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.lightning_stop_studio(
                idempotency_key=idempotency_key,
                studio_name=studio_name,
                restart_only=restart_only,
                remove_ssh_config=remove_ssh_config,
                session_id=session_id,
            )
        )

    # ------------------------------------------------------------------
    # Deterministic Integrity Linter & Adaptive Learning Engine
    # ------------------------------------------------------------------

    @server.tool(
        description="Run the deterministic static + dynamic + learned integrity audit across the entire archive and Parquet telemetry store."
    )
    def audit_archive_integrity(
        include_info: bool = False,
        include_dismissed: bool = False,
        persist_alerts: bool = False,
        learn: bool = False,
        limit_findings: int = 200,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.audit_archive_integrity(
                include_info=include_info,
                include_dismissed=include_dismissed,
                persist_alerts=persist_alerts,
                learn=learn,
                limit_findings=limit_findings,
            )
        )

    @server.tool(
        description="Run deterministic physics, telemetry, multiplier, and learned integrity checks on a single run."
    )
    def audit_run_integrity(
        run_id: str,
        include_info: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.audit_run_integrity(
                run_id=run_id,
                include_info=include_info,
            )
        )

    @server.tool(
        description="Run deterministic claim-vs-data, narrative, methodology, and linked-run integrity checks on a single experiment (UUID or short_code)."
    )
    def audit_experiment_integrity(
        experiment_id_or_code: str,
        include_info: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.audit_experiment_integrity(
                experiment_id_or_code=experiment_id_or_code,
                include_info=include_info,
            )
        )

    @server.tool(
        description="Record operator/human verdict feedback (confirmed_catch, false_positive, acknowledged) to update Bayesian rule precision, threshold calibration, and finding dismissals."
    )
    def record_integrity_feedback(
        idempotency_key: str,
        finding_id: str,
        rule_id: str,
        entity_type: Literal["run", "experiment", "archive"],
        entity_id: str,
        verdict: FeedbackVerdict,
        note: str = "",
        recorded_by: str = "operator",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.record_integrity_feedback(
                idempotency_key=idempotency_key,
                finding_id=finding_id,
                rule_id=rule_id,
                entity_type=entity_type,
                entity_id=entity_id,
                verdict=verdict,
                note=note,
                recorded_by=recorded_by,
            )
        )

    @server.tool(
        description="Teach (upsert) a project-specific deterministic integrity invariant rule enforced during archive, run, and experiment audits."
    )
    def teach_integrity_rule(
        idempotency_key: str,
        rule_id: str,
        title: str,
        field_name: str,
        operator: CustomRuleOperator,
        threshold_value: float | str | bool,
        target: CustomRuleTarget = "run",
        severity: Literal["critical", "warning", "info"] = "warning",
        when_axis: str | None = None,
        when_verdict: str | None = None,
        when_tier: str | None = None,
        rationale: str = "",
        created_by: str = "operator",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.teach_integrity_rule(
                idempotency_key=idempotency_key,
                rule_id=rule_id,
                title=title,
                field_name=field_name,
                operator=operator,
                threshold_value=threshold_value,
                target=target,
                severity=severity,
                when_axis=when_axis,
                when_verdict=when_verdict,
                when_tier=when_tier,
                rationale=rationale,
                created_by=created_by,
            )
        )

    # ------------------------------------------------------------------
    # Approvals Inbox, Graduation PRs & Push Webhook Notifications
    # ------------------------------------------------------------------

    @server.tool(
        description="List pending or historical human/operator approval requests (e.g., frontier promotions, T3 runs, Zone C overrides)."
    )
    def list_approval_requests(
        status: ApprovalStatus | None = "pending",
        request_kind: ApprovalKind | None = None,
        limit: int = 50,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.list_approval_requests(
                status=status,
                request_kind=request_kind,
                limit=limit,
            )
        )

    @server.tool(
        description="Approve or reject a pending ApprovalRequest and optionally execute frontier promotion or open a graduation PR."
    )
    def decide_approval_request(
        idempotency_key: str,
        approval_id: str,
        decision: ApprovalDecision,
        note: str = "",
        decided_by: str = "operator",
        execute_action: bool = True,
        open_graduation_pr: bool = False,
        head_branch: str | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.decide_approval_request(
                idempotency_key=idempotency_key,
                approval_id=approval_id,
                decision=decision,
                note=note,
                decided_by=decided_by,
                execute_action=execute_action,
                open_graduation_pr=open_graduation_pr,
                head_branch=head_branch,
            )
        )

    @server.tool(
        description="Open a structured GitHub graduation pull request for a winning run with its deterministic ReiShI Integrity Auditor verification badge."
    )
    def open_graduation_pr(
        idempotency_key: str,
        run_id: str,
        experiment_id_or_code: str | None = None,
        head_branch: str | None = None,
        base_branch: str | None = None,
        draft: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.open_graduation_pr(
                idempotency_key=idempotency_key,
                run_id=run_id,
                experiment_id_or_code=experiment_id_or_code,
                head_branch=head_branch,
                base_branch=base_branch,
                draft=draft,
            )
        )

    @server.tool(
        description="Send a signed push notification webhook event (Generic JSON, Discord embed, or Slack blocks) for automation alerts."
    )
    def send_notification_webhook(
        idempotency_key: str,
        event_kind: WebhookEventKind,
        title: str,
        message: str,
        severity: WebhookSeverity = "info",
        metadata: dict[str, Any] | None = None,
        force: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.send_notification_webhook(
                idempotency_key=idempotency_key,
                event_kind=event_kind,
                title=title,
                message=message,
                severity=severity,
                metadata=metadata,
                force=force,
            )
        )

    # ------------------------------------------------------------------
    # Zone-B Recursive Self-Improving Harness, Guard, Replay & Protocols
    # ------------------------------------------------------------------

    @server.tool(
        description=(
            "Inspect the active Zone-B self-improving research harness (h0 -> k1 -> k2...), "
            "scoped editable files, binding bottleneck diagnosis, candidate branches, "
            "CHANGE.json credit calibration accuracy, and frozen campaign protocols."
        )
    )
    def get_harness_state(branch_limit: int = 30) -> list[types.TextContent]:
        return _text_block(svc.get_harness_state(branch_limit=branch_limit))

    @server.tool(
        description=(
            "Export a curated allowlisted non-sealed evidence bundle (active harness files, "
            "branch diffs/rejections, bottleneck diagnosis, integrity summary, archive outcomes, "
            "and MCP trace stats; strictly excludes sealed_audit and secrets) for a self-improvement session."
        )
    )
    def package_harness_evidence(
        max_branches: int = 12,
        max_experiments: int = 20,
        max_traces: int = 40,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.package_harness_evidence(
                max_branches=max_branches,
                max_experiments=max_experiments,
                max_traces=max_traces,
            )
        )

    @server.tool(
        description=(
            "Stage a scoped Zone-B harness edit with a mandatory machine-checked CHANGE.json manifest. "
            "Auto-reverts out-of-scope edits, blocks duplicate digests, runs the Static Harness Guard "
            "(emitting GUARD.md on violation), and runs the ID-invariance + Shuffled-Target Leakage Audit "
            "on any modified scripts/*.py."
        )
    )
    def propose_harness_edit(
        idempotency_key: str,
        scope: HarnessScope,
        file_updates: dict[str, str],
        mechanism: str,
        change: str,
        expected: dict[str, dict[str, Any]],
        components: list[str] | None = None,
        deleted_files: list[str] | None = None,
        created_by: str = "agent",
        parent_version_id: str | None = None,
        forbidden_tokens: list[str] | None = None,
        run_shuffled_audit: bool = True,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.propose_harness_edit(
                idempotency_key=idempotency_key,
                scope=scope,
                file_updates=file_updates,
                mechanism=mechanism,
                change=change,
                expected=expected,
                components=components,
                deleted_files=deleted_files,
                created_by=created_by,
                parent_version_id=parent_version_id,
                forbidden_tokens=forbidden_tokens,
                run_shuffled_audit=run_shuffled_audit,
            )
        )

    @server.tool(
        description=(
            "Evaluate a staged Zone-B candidate branch via paired offline archive replay with "
            "> 1 SE pooled-variance statistical gating, zero reliable-gate regression enforcement, "
            "optional shadow-twin comparison, and CHANGE.json predicted-vs-observed credit scoring."
        )
    )
    def replay_harness_candidate(
        idempotency_key: str,
        branch_id: str,
        observations: list[dict[str, Any]] | None = None,
        primary_gate: str | None = None,
        min_se_multiple: float = 1.0,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.replay_harness_candidate(
                idempotency_key=idempotency_key,
                branch_id=branch_id,
                observations=observations,
                primary_gate=primary_gate,
                min_se_multiple=min_se_multiple,
            )
        )

    @server.tool(
        description=(
            "Atomically promote a verified Zone-B candidate branch (must pass Static Guard, "
            "Shuffled-Target Audit, and > 1 SE Paired Replay) to active version k{N} and "
            "register a linked OperatorVersion."
        )
    )
    def promote_harness_branch(
        idempotency_key: str,
        branch_id: str,
        actor: str = "agent",
        force: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.promote_harness_branch(
                idempotency_key=idempotency_key,
                branch_id=branch_id,
                actor=actor,
                force=force,
            )
        )

    @server.tool(
        description="Atomically roll back the active Zone-B harness to a previous snapshot (e.g., h0 or k1)."
    )
    def rollback_harness_version(
        idempotency_key: str,
        target_version_id: str,
        reason: str,
        actor: str = "agent",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.rollback_harness_version(
                idempotency_key=idempotency_key,
                target_version_id=target_version_id,
                reason=reason,
                actor=actor,
            )
        )

    @server.tool(
        description=(
            "Deterministically graft two complementary, non-conflicting Zone-B candidate branches "
            "built on the same parent version into a combined candidate ready for paired replay."
        )
    )
    def graft_harness_branches(
        idempotency_key: str,
        branch_a_id: str,
        branch_b_id: str,
        actor: str = "composer",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.graft_harness_branches(
                idempotency_key=idempotency_key,
                branch_a_id=branch_a_id,
                branch_b_id=branch_b_id,
                actor=actor,
            )
        )

    @server.tool(
        description=(
            "Freeze or verify a campaign protocol.json SHA-256 digest covering active Zone-B harness, "
            "config, eval/scaling/RSI settings, and optional extra files to prevent silent mid-study drift."
        )
    )
    def freeze_campaign_protocol(
        idempotency_key: str,
        campaign_id: str,
        action: Literal["freeze", "verify"] = "freeze",
        extra_files: list[str] | None = None,
        notes: str = "",
        allow_protocol_change: bool = False,
        created_by: str = "agent",
    ) -> list[types.TextContent]:
        return _text_block(
            svc.freeze_campaign_protocol(
                idempotency_key=idempotency_key,
                campaign_id=campaign_id,
                action=action,
                extra_files=extra_files,
                notes=notes,
                allow_protocol_change=allow_protocol_change,
                created_by=created_by,
            )
        )

    @server.tool(
        description=(
            "Worst-case lookahead affordability check before starting a new recursive step: "
            "verifies remaining GPU-hours and daily API USD budget cover candidate + confirmation + eval runs."
        )
    )
    def check_lookahead_budget(
        candidate_gpu_hours: float,
        confirmation_runs: int = 1,
        eval_gpu_hours_per_run: float = 0.0,
        estimated_api_cost_usd: float = 0.0,
        daily_api_cost_used_usd: float = 0.0,
        requested_arms: int = 1,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.check_lookahead_budget(
                candidate_gpu_hours=candidate_gpu_hours,
                confirmation_runs=confirmation_runs,
                eval_gpu_hours_per_run=eval_gpu_hours_per_run,
                estimated_api_cost_usd=estimated_api_cost_usd,
                daily_api_cost_used_usd=daily_api_cost_used_usd,
                requested_arms=requested_arms,
            )
        )

    @server.tool(
        description=(
            "Inspect live closed-loop RSI recursion status: active Zone-B harness guidance, "
            "CPT checkpoint compute-multiplier gains, pending feedback signals, hash-chained ledger health, "
            "adaptive arXiv queries, recent cycle history, and optional 2-pass determinism & ledger verification."
        )
    )
    def get_recursion_status(
        cycle_limit: int = 15,
        verify_determinism: bool = False,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.get_recursion_status(
                cycle_limit=cycle_limit,
                verify_determinism=verify_determinism,
            )
        )

    @server.tool(
        description=(
            "Execute a deterministic, 8-point quorum-guarded closed-loop RSI recursion cycle: auto-ingest, "
            "Skeptic audit backfill & CPT gain detection, idea outcome closure & source hit-rate calibration, "
            "prior-art-gated feedback idea synthesis, Zone-B memory.md & guardrails.md distillation with "
            "citation grounding, K-fold + temporal + permutation-tested scripts/idea_ranker.py evolution "
            "(auto_quorum or stage_only), anti-oscillation cooldown, bidirectional integrity calibration + "
            "incident rule mining, surrogate + calibrated inbox re-ranking, and 3-signal rollback watchdog."
        )
    )
    def run_recursion_cycle(
        idempotency_key: str,
        dry_run: bool = False,
        promotion_mode: Literal["auto_quorum", "stage_only"] | None = None,
        skip_if_unchanged: bool = False,
        auto_ingest: bool = True,
        close_runs: bool = True,
        synthesize_ideas: bool = True,
        distill_memory: bool = True,
        distill_guardrails: bool = True,
        evolve_ranker: bool = True,
        calibrate_integrity: bool = True,
        rerank_inbox: bool = True,
        sync_literature: bool = False,
        rollback_watchdog: bool = True,
        max_skeptic_backfill: int | None = None,
        max_ideas_to_spawn: int | None = None,
        k_folds: int = 5,
        max_overfit_gap: float | None = None,
    ) -> list[types.TextContent]:
        return _text_block(
            svc.run_recursion_cycle(
                idempotency_key=idempotency_key,
                dry_run=dry_run,
                promotion_mode=promotion_mode,
                skip_if_unchanged=skip_if_unchanged,
                auto_ingest=auto_ingest,
                close_runs=close_runs,
                synthesize_ideas=synthesize_ideas,
                distill_memory=distill_memory,
                distill_guardrails=distill_guardrails,
                evolve_ranker=evolve_ranker,
                calibrate_integrity=calibrate_integrity,
                rerank_inbox=rerank_inbox,
                sync_literature=sync_literature,
                rollback_watchdog=rollback_watchdog,
                max_skeptic_backfill=max_skeptic_backfill,
                max_ideas_to_spawn=max_ideas_to_spawn,
                k_folds=k_folds,
                max_overfit_gap=max_overfit_gap,
            )
        )

    return server


def run_mcp_server(
    cfg: ReishiConfig,
    *,
    transport: str | None = None,
    host: str | None = None,
    port: int | None = None,
    base_dir: Path | None = None,
) -> None:
    """Start the ReiShI MCP server over ``stdio`` or ``streamable-http``."""
    eff_transport = transport or cfg.mcp.transport
    eff_host = host or cfg.mcp.bind_host
    eff_port = port if port is not None else cfg.mcp.bind_port

    logger = McpTraceLogger(cfg, base_dir=base_dir)
    try:
        with ReishiMcpService(cfg, base_dir=base_dir) as service:
            server = create_mcp_server(
                cfg,
                base_dir=base_dir,
                service=service,
                trace_logger=logger,
            )
            if eff_transport == "stdio":
                server.run(transport="stdio")
            elif eff_transport == "streamable-http":
                server.run(transport="streamable-http", host=eff_host, port=eff_port)
            else:
                raise ValueError(
                    f"Unsupported MCP transport {eff_transport!r}; expected 'stdio' or 'streamable-http'."
                )
    finally:
        logger.close()


__all__ = [
    "create_mcp_server",
    "run_mcp_server",
]
