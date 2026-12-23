"""Uncheatable eval suite rotation and Pareto-frontier back-evaluation planner."""

from __future__ import annotations

import sqlalchemy as sa
from pydantic import BaseModel, ConfigDict

from reishi.storage.database import DatabaseManager
from reishi.storage.models import EvalSuite, Run
from reishi.storage.telemetry_query import DuckDBTelemetryReader


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BackEvalJob(_StrictModel):
    """Single missing `(run_id, eval_suite_id)` back-evaluation job for a frontier checkpoint."""

    run_id: str
    checkpoint_uri: str
    missing_eval_suite_id: str
    reason: str


class BackEvalPlan(_StrictModel):
    """Complete back-evaluation plan across active eval suites and completed frontier runs."""

    active_suites: list[str]
    frontier_runs_checked: int
    jobs: list[BackEvalJob]


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def plan_suite_rotation_back_evals(
    db: DatabaseManager,
    reader: DuckDBTelemetryReader,
    *,
    suite_kind: str = "uncheatable",
) -> BackEvalPlan:
    """Identify completed Pareto-frontier runs missing evaluations on active suites of `suite_kind`."""
    with db.session() as sess:
        active_suite_rows = list(
            sess.execute(
                sa.select(EvalSuite.eval_suite_id)
                .where(EvalSuite.suite_kind == suite_kind, EvalSuite.is_active.is_(True))
                .order_by(EvalSuite.eval_suite_id.asc())
            ).scalars()
        )
        frontier_run_rows = list(
            sess.execute(
                sa.select(Run.run_id, Run.checkpoint_uri)
                .where(
                    Run.status == "completed",
                    Run.is_pareto_frontier.is_(True),
                    Run.checkpoint_uri.is_not(None),
                )
                .order_by(Run.run_id.asc())
            ).all()
        )

    active_suites = [str(s) for s in active_suite_rows]
    frontier_runs = [
        (str(run_id), str(ckpt_uri))
        for run_id, ckpt_uri in frontier_run_rows
        if ckpt_uri is not None and str(ckpt_uri).strip()
    ]

    if not active_suites or not frontier_runs:
        return BackEvalPlan(
            active_suites=active_suites,
            frontier_runs_checked=len(frontier_runs),
            jobs=[],
        )

    run_in = ", ".join(_sql_quote(rid) for rid, _ in frontier_runs)
    suite_in = ", ".join(_sql_quote(sid) for sid in active_suites)
    sql = (
        "SELECT DISTINCT run_id, eval_suite_id "
        "FROM eval_results "
        f"WHERE run_id IN ({run_in}) AND eval_suite_id IN ({suite_in})"
    )
    query_result = reader.query_metrics_sql(sql, limit=50_000, max_bytes=16_777_216)
    evaluated_pairs: set[tuple[str, str]] = {
        (str(row[0]), str(row[1])) for row in query_result.rows
    }

    jobs: list[BackEvalJob] = []
    for run_id, ckpt_uri in frontier_runs:
        for suite_id in active_suites:
            if (run_id, suite_id) not in evaluated_pairs:
                jobs.append(
                    BackEvalJob(
                        run_id=run_id,
                        checkpoint_uri=ckpt_uri,
                        missing_eval_suite_id=suite_id,
                        reason=(
                            f"Completed Pareto-frontier run '{run_id}' has no eval_results rows "
                            f"for active {suite_kind} suite '{suite_id}'"
                        ),
                    )
                )

    return BackEvalPlan(
        active_suites=active_suites,
        frontier_runs_checked=len(frontier_runs),
        jobs=jobs,
    )


__all__ = [
    "BackEvalJob",
    "BackEvalPlan",
    "plan_suite_rotation_back_evals",
]
