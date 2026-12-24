"""Stable JSON encoding and explicit no-overwrite persistence."""

import json
from pathlib import Path

from agent_eval_lab.evaluation.schemas import EvaluationRunResult


def to_json(result: EvaluationRunResult) -> str:
    return (
        json.dumps(
            result.model_dump(mode="json"), sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    )


def write_result(result: EvaluationRunResult, path: str | Path) -> None:
    destination = Path(path)
    encoded = to_json(result)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)


def exit_code(result: EvaluationRunResult) -> int:
    summary = result.summary
    if summary.execution_errors or summary.evaluation_errors or summary.skipped:
        return 4
    if summary.failed_tasks or summary.inconclusive_tasks:
        return 3
    return 0


def readable_summary(result: EvaluationRunResult) -> str:
    summary = result.summary
    rate = (
        "unavailable"
        if summary.task_success_rate is None
        else f"{summary.task_success_rate:.1%}"
    )
    return (
        f"Evaluation {result.evaluation_run_id}\n"
        f"Dataset: {result.dataset_name} {result.dataset_version}\n"
        f"Selected/attempted/completed: {summary.total_selected}/"
        f"{summary.attempted}/{summary.completed}\n"
        f"Tasks passed/failed/inconclusive: {summary.passed_tasks}/"
        f"{summary.failed_tasks}/{summary.inconclusive_tasks}\n"
        f"Execution/evaluation errors; skipped: {summary.execution_errors}/"
        f"{summary.evaluation_errors}; {summary.skipped}\n"
        f"Task success: {rate} (denominator {summary.task_success_denominator})"
    )
