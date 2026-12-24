"""Sequential evaluation with a question-only injected execution interface."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from agent_eval_lab.evaluation.aggregation import aggregate
from agent_eval_lab.evaluation.answers import evaluate_answer
from agent_eval_lab.evaluation.evaluators import (
    evaluate_arguments,
    evaluate_execution,
    evaluate_selection,
    evaluate_task,
    evaluate_trajectory,
    metric,
)
from agent_eval_lab.evaluation.matching import match_trajectory
from agent_eval_lab.evaluation.schemas import (
    CHECKS,
    CaseEvaluationResult,
    Efficiency,
    EvaluationCase,
    EvaluationDataset,
    EvaluationRunResult,
    ExecutionConfiguration,
)
from agent_eval_lab.schemas import ExecutionResult

SYSTEMIC_ERRORS = frozenset(
    {
        "missing_credentials",
        "invalid_credentials",
        "unsupported_provider",
        "unavailable_model",
        "quota_exhausted",
        "rate_limit",
        "tracing_configuration",
    }
)


def evaluate_case(
    case: EvaluationCase, execution: ExecutionResult | None
) -> CaseEvaluationResult:
    """Score existing evidence; never invoke tools or generate reference answers."""
    if execution is None:
        metrics = [
            metric(name, "inconclusive", "Execution evidence is unavailable.")
            for name in CHECKS
        ]
        outcome, task = evaluate_task(case, None, metrics, None)
        return CaseEvaluationResult(
            case=case,
            metrics=[*metrics, task],
            outcome=outcome,
            error_category="execution_exception",
            error_detail="Agent callable failed to return valid execution evidence.",
        )
    try:
        # Reject invalid/non-finite injected data before it can enter persisted JSON.
        json.dumps(execution.model_dump(mode="json"), allow_nan=False)
        match = match_trajectory(case, execution.tool_calls)
        metrics = []
        functions = (
            ("tool_selection", lambda: evaluate_selection(case, execution, match)),
            ("tool_arguments", lambda: evaluate_arguments(case, execution, match)),
            ("tool_execution", lambda: evaluate_execution(case, execution, match)),
            ("answer_correctness", lambda: evaluate_answer(case, execution)),
            ("trajectory", lambda: evaluate_trajectory(case, execution, match)),
        )
        for name, function in functions:
            try:
                metrics.append(function())
            except Exception:
                metrics.append(
                    metric(
                        name,
                        "error",
                        (
                            "Evaluator could not compute this check; no raw e"
                            "xception retained."
                        ),
                    )
                )
        outcome, task = evaluate_task(case, execution, metrics, match)
        efficiency = Efficiency(
            latency_seconds=execution.latency_seconds,
            input_tokens=execution.input_tokens,
            output_tokens=execution.output_tokens,
            total_tokens=execution.total_tokens,
            model_call_count=execution.model_call_count,
            requested_tool_call_count=len(execution.tool_calls),
            executed_tool_call_count=sum(
                call.executed for call in execution.tool_calls
            ),
            successful_tool_call_count=sum(
                call.executed and call.status == "success"
                for call in execution.tool_calls
            ),
            extra_tool_call_count=None
            if match.ambiguous
            else max(0, len(match.calls) - len(match.reference.calls)),
            reference_ambiguous=match.ambiguous,
        )
        return CaseEvaluationResult(
            case=case,
            execution=execution,
            metrics=[*metrics, task],
            outcome=outcome,
            selected_reference=match.index,
            efficiency=efficiency,
            error_category=execution.error_category
            if execution.status != "success"
            else None,
            error_detail=execution.error_detail
            if execution.status != "success"
            else None,
        )
    except Exception:
        metrics = [
            metric(
                name,
                "error",
                "Evaluation evidence is invalid or could not be processed.",
            )
            for name in CHECKS
        ]
        return CaseEvaluationResult(
            case=case,
            metrics=[
                *metrics,
                metric("task_success", "error", "Evaluation failed safely."),
            ],
            outcome="evaluation_error",
            error_category="invalid_evaluation_evidence",
            error_detail=(
                "Execution evidence could not be evaluated; no raw exception retained."
            ),
        )


def run_evaluation(
    dataset: EvaluationDataset,
    execute: Callable[[str], ExecutionResult],
    *,
    cases: list[EvaluationCase] | None = None,
    configuration: ExecutionConfiguration | None = None,
) -> EvaluationRunResult:
    """Run selected independent questions; references never enter execute().

    Callers own the trusted execution callable. The CLI supplies the existing live
    runner only after opt-in, complete dataset validation and bounded selection.
    """
    selected = list(dataset.cases if cases is None else cases)
    known = {case.case_id: case for case in dataset.cases}
    if (
        not selected
        or len({case.case_id for case in selected}) != len(selected)
        or any(
            case.case_id not in known or case != known[case.case_id]
            for case in selected
        )
    ):
        raise ValueError(
            "Selection must contain unique cases from the validated dataset."
        )
    results = []
    stop_reason = None
    for case in selected:
        if stop_reason:
            results.append(
                CaseEvaluationResult(
                    case=case,
                    metrics=[],
                    outcome="skipped",
                    error_category="systemic_stop",
                    error_detail="Not attempted after a systemic execution failure.",
                )
            )
            continue
        try:
            execution = execute(case.question)
            if not isinstance(execution, ExecutionResult):
                raise TypeError("Execution callable must return ExecutionResult")
        except Exception as exc:
            category = getattr(exc, "category", None)
            if isinstance(category, str) and category in SYSTEMIC_ERRORS:
                stop_reason = category
            execution = None
        result = evaluate_case(case, execution)
        if execution is None and stop_reason:
            result.error_category = stop_reason
        results.append(result)
        if (
            execution is not None
            and execution.status != "success"
            and execution.error_category in SYSTEMIC_ERRORS
        ):
            stop_reason = execution.error_category
    return EvaluationRunResult(
        evaluation_run_id=str(uuid4()),
        timestamp_utc=datetime.now(UTC),
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        dataset_content_hash=dataset.content_hash,
        selected_case_ids=[case.case_id for case in selected],
        configuration=configuration or ExecutionConfiguration(),
        observed_model_names=sorted(
            {
                call.model_name
                for result in results
                if result.execution is not None
                for call in result.execution.model_calls
                if call.model_name
            }
        ),
        summary=aggregate(results),
        cases=results,
        stop_reason=stop_reason,
    )
