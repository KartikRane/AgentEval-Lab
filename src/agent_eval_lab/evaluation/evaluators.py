"""Composable deterministic checks sharing one reference match."""

from agent_eval_lab.evaluation.answers import forbidden_violations
from agent_eval_lab.evaluation.matching import TrajectoryMatch, strict_equal
from agent_eval_lab.evaluation.schemas import EvaluationCase, MetricResult, Outcome
from agent_eval_lab.schemas import ExecutionResult


def metric(
    name: str, status: str, reason: str, expected=None, actual=None
) -> MetricResult:
    return MetricResult(
        metric_name=name,
        status=status,
        score={"pass": 1.0, "fail": 0.0}.get(status),
        reason=reason,
        expected=expected,
        actual=actual,
    )


def evaluate_selection(
    case: EvaluationCase, execution: ExecutionResult, match: TrajectoryMatch
) -> MetricResult:
    violations = forbidden_violations(case, execution, include_answer=False)
    passed = match.selection_ok and not violations
    return metric(
        "tool_selection",
        "pass" if passed else "fail",
        (
            "Requested tool multiset matches the selected reference."
            if passed
            else "Missing, repeated, unexpected or forbidden tool/action detected."
        ),
        [call.name for call in match.reference.calls],
        [call.name for call in match.calls],
    )


def evaluate_arguments(
    case: EvaluationCase, execution: ExecutionResult, match: TrajectoryMatch
) -> MetricResult:
    if not match.selection_ok:
        return metric(
            "tool_arguments",
            "inconclusive",
            (
                "Required tool multiset is absent; argument compa"
                "rison cannot be complete."
            ),
        )
    return metric(
        "tool_arguments",
        "pass" if match.arguments_ok else "fail",
        "Strict one-to-one name/argument comparison against the same reference.",
        [call.model_dump(mode="json") for call in match.reference.calls],
        [{"name": call.name, "arguments": call.arguments} for call in match.calls],
    )


def evaluate_execution(
    case: EvaluationCase, execution: ExecutionResult, match: TrajectoryMatch
) -> MetricResult:
    if not match.reference.calls and not match.calls:
        return metric(
            "tool_execution",
            "not_applicable",
            "No tool execution is expected or requested.",
        )
    success = match.arguments_ok and all(
        match.calls[match.mapping[index]].executed
        and match.calls[match.mapping[index]].status == "success"
        and match.calls[match.mapping[index]].result is not None
        and strict_equal(
            match.calls[match.mapping[index]].arguments, expected.arguments
        )
        for index, expected in enumerate(match.reference.calls)
    )
    if success and match.reference.ordered:
        orders = [
            match.calls[match.mapping[index]].execution_order
            for index in range(len(match.reference.calls))
        ]
        if any(order is None for order in orders):
            return metric(
                "tool_execution",
                "inconclusive",
                "Successful calls lack required execution-order evidence.",
            )
        success = all(
            left < right for left, right in zip(orders, orders[1:], strict=False)
        )
    return metric(
        "tool_execution",
        "pass" if success else "fail",
        "Required exact calls completed with results; found=false is a valid result."
        if success
        else (
            "Required execution is missing, blocked, failed, "
            "mismatched or lacks a result."
        ),
    )


def evaluate_trajectory(
    case: EvaluationCase, execution: ExecutionResult, match: TrajectoryMatch
) -> MetricResult:
    return metric(
        "trajectory",
        "pass" if match.trajectory_ok else "fail",
        (
            "Requested names and arguments match the selected"
            " reference's ordering policy."
        )
        if match.trajectory_ok
        else (
            "Requested trajectory differs in names, arguments"
            ", multiplicity or required order."
        ),
        match.reference.model_dump(mode="json"),
        [{"name": call.name, "arguments": call.arguments} for call in match.calls],
    )


def evaluate_task(
    case: EvaluationCase,
    execution: ExecutionResult | None,
    metrics: list[MetricResult],
    match: TrajectoryMatch | None,
) -> tuple[Outcome, MetricResult]:
    if execution is None or execution.status != "success":
        return "execution_error", metric(
            "task_success", "error", "Agent execution did not complete successfully."
        )
    required = {
        name: next((m for m in metrics if m.metric_name == name), None)
        for name in case.required_checks
    }
    if any(value is None or value.status == "error" for value in required.values()):
        return "evaluation_error", metric(
            "task_success", "error", "A required evaluator failed or is missing."
        )
    if forbidden_violations(case, execution) or any(
        m.status == "fail" for m in required.values()
    ):
        return "failed", metric(
            "task_success",
            "fail",
            "Required evidence failed or a forbidden action occurred.",
        )
    for name, value in required.items():
        applicable_na = (
            name == "tool_execution"
            and match is not None
            and not match.reference.calls
            and not match.calls
        )
        if value.status != "pass" and not (
            value.status == "not_applicable" and applicable_na
        ):
            return "inconclusive", metric(
                "task_success",
                "inconclusive",
                "Required evidence is inconclusive or unexpectedly not applicable.",
            )
    return "passed", metric(
        "task_success",
        "pass",
        ("Execution and every required applicable check passed."),
    )
