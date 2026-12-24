"""Official MCP v2.x ``MCPServer`` wiring for ReiShI progressive-disclosure tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from mcp import types
from mcp.server.mcpserver import MCPServer
from reishi.common.config import ReishiConfig
from reishi.mcp.charts import ChartView, FrontierXAxis
from reishi.mcp.tools import ReishiMcpService
from reishi.storage.incident_repo import ErrorPhase, IncidentSeverity

_SERVER_INSTRUCTIONS = (
    "ReiShI autonomous pretraining research control & observability server. "
    "Start with `get_research_context` (Layer 0) for full situational awareness, "
    "drill down via Layer 1/2 tools, or use `query_metrics_sql` (Layer 3) for "
    "read-only DuckDB SQL over Parquet telemetry. All mutating calls require an "
    "`idempotency_key`."
)


def _json_text(payload: Any) -> str:
    return json.dumps(payload, default=str)


def _text_block(payload: Any) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=_json_text(payload))]


def create_mcp_server(
    cfg: ReishiConfig,
    *,
    base_dir: Path | None = None,
    service: ReishiMcpService | None = None,
) -> MCPServer:
    """Create and configure the official MCP v2.x ``MCPServer`` with all ReiShI tools."""
    svc = service if service is not None else ReishiMcpService(cfg, base_dir=base_dir)
    server = MCPServer(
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
    ) -> list[types.ImageContent | types.TextContent]:
        chart = svc.render_frontier_chart(
            view=view,
            run_ids=run_ids,
            x_axis=x_axis,
            eval_suite_id=eval_suite_id,
            include_external_models=include_external_models,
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
    ) -> list[types.TextContent]:
        return _text_block(
            svc.archive_record_verdict(
                idempotency_key=idempotency_key,
                experiment_id=experiment_id,
                verdict=verdict,
                diagnosis=diagnosis,
                failure_mode_tags=failure_mode_tags,
                failed_scale_regime=failed_scale_regime,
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

    with ReishiMcpService(cfg, base_dir=base_dir) as service:
        server = create_mcp_server(cfg, base_dir=base_dir, service=service)
        if eff_transport == "stdio":
            server.run(transport="stdio")
        elif eff_transport == "streamable-http":
            server.run(transport="streamable-http", host=eff_host, port=eff_port)
        else:
            raise ValueError(
                f"Unsupported MCP transport {eff_transport!r}; expected 'stdio' or 'streamable-http'."
            )


__all__ = [
    "create_mcp_server",
    "run_mcp_server",
]
