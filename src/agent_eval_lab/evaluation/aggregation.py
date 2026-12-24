"""Explicit denominators and missing-data counts; no weighted task scores."""

from collections import Counter
from statistics import mean, median

from agent_eval_lab.evaluation.schemas import (
    CHECKS,
    CaseEvaluationResult,
    EvaluationSummary,
    GroupSummary,
    MeasurementSummary,
    MetricAggregate,
)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def group_summary(cases: list[CaseEvaluationResult]) -> GroupSummary:
    attempted = [case for case in cases if case.outcome != "skipped"]
    outcomes = Counter(case.outcome for case in cases)
    aggregates = {}
    for name in (*CHECKS, "task_success"):
        counts = Counter()
        for case in attempted:
            entry = next(
                (item for item in case.metrics if item.metric_name == name), None
            )
            counts[entry.status if entry is not None else "error"] += 1
        denominator = counts["pass"] + counts["fail"]
        aggregates[name] = MetricAggregate(
            passed=counts["pass"],
            failed=counts["fail"],
            inconclusive=counts["inconclusive"],
            errors=counts["error"],
            not_applicable=counts["not_applicable"],
            denominator=denominator,
            pass_rate=_ratio(counts["pass"], denominator),
            coverage_denominator=len(attempted),
            coverage=_ratio(denominator, len(attempted)),
        )
    conclusive = outcomes["passed"] + outcomes["failed"]
    return GroupSummary(
        total_selected=len(cases),
        attempted=len(attempted),
        completed=sum(
            case.execution is not None and case.execution.status == "success"
            for case in attempted
        ),
        passed_tasks=outcomes["passed"],
        failed_tasks=outcomes["failed"],
        inconclusive_tasks=outcomes["inconclusive"],
        execution_errors=outcomes["execution_error"],
        evaluation_errors=outcomes["evaluation_error"],
        skipped=outcomes["skipped"],
        task_success_rate=_ratio(outcomes["passed"], len(attempted)),
        task_success_denominator=len(attempted),
        conclusive_task_success_rate=_ratio(outcomes["passed"], conclusive),
        conclusive_task_denominator=conclusive,
        metrics=aggregates,
    )


def aggregate(cases: list[CaseEvaluationResult]) -> EvaluationSummary:
    attempted = [case for case in cases if case.outcome != "skipped"]
    measurements = {}
    fields = (
        "latency_seconds",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "model_call_count",
        "requested_tool_call_count",
        "executed_tool_call_count",
        "successful_tool_call_count",
        "extra_tool_call_count",
    )
    for field in fields:
        values = [
            getattr(case.efficiency, field)
            for case in attempted
            if getattr(case.efficiency, field) is not None
        ]
        measurements[field] = MeasurementSummary(
            measured_cases=len(values),
            missing_cases=len(attempted) - len(values),
            total_recorded=sum(values) if values else None,
            mean=mean(values) if values else None,
            median=median(values) if values else None,
        )
    return EvaluationSummary(
        **group_summary(cases).model_dump(),
        efficiency=measurements,
        by_category={
            key: group_summary([case for case in cases if case.case.category == key])
            for key in sorted({case.case.category for case in cases})
        },
        by_difficulty={
            key: group_summary([case for case in cases if case.case.difficulty == key])
            for key in sorted({case.case.difficulty for case in cases})
        },
    )
