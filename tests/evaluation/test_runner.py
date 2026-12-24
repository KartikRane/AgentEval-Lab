"""Offline integration, error isolation, coverage and persistence semantics."""

import json
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from agent_eval_lab.config import Settings
from agent_eval_lab.evaluation.aggregation import aggregate
from agent_eval_lab.evaluation.dataset import select_cases
from agent_eval_lab.evaluation.evaluators import metric
from agent_eval_lab.evaluation.reporting import exit_code, to_json, write_result
from agent_eval_lab.evaluation.runner import evaluate_case, run_evaluation
from agent_eval_lab.evaluation.schemas import CaseEvaluationResult, EvaluationRunResult
from agent_eval_lab.runner import run_agent


def test_full_offline_integration_question_only(golden, make_execution):
    seen = []

    def execute(question):
        assert isinstance(question, str)
        seen.append(question)
        return make_execution()

    result = run_evaluation(
        golden, execute, cases=select_cases(golden, case_ids=["status_001"])
    )
    assert seen == [golden.cases[0].question]
    assert result.summary.passed_tasks == result.summary.attempted == 1
    assert result.summary.task_success_rate == 1
    assert result.dataset_content_hash == golden.content_hash
    assert result.timestamp_utc.utcoffset().total_seconds() == 0
    assert EvaluationRunResult.model_validate_json(to_json(result)) == result
    assert to_json(result) == to_json(result)
    assert exit_code(result) == 0


def test_actual_agent_loop_evaluated_offline(golden, model_factory):
    model = model_factory(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "offline-id",
                        "name": "get_ticket_status",
                        "args": {"ticket_id": "IT-001"},
                    }
                ],
            ),
            AIMessage(content="IT-001 is open."),
        ]
    )
    result = run_evaluation(
        golden,
        lambda question: run_agent(question, Settings(), model=model),
        cases=golden.cases[:1],
    )
    assert result.cases[0].outcome == "passed"
    assert result.summary.efficiency["model_call_count"].total_recorded == 2
    assert result.summary.efficiency["total_tokens"].total_recorded is None


def test_wrong_answer_fails_without_execution_failure(golden, make_execution):
    result = run_evaluation(
        golden,
        lambda question: make_execution("IT-001 is closed."),
        cases=golden.cases[:1],
    )
    assert result.summary.failed_tasks == 1
    assert result.summary.completed == 1
    assert result.summary.execution_errors == 0
    assert result.summary.task_success_rate == 0
    assert exit_code(result) == 3


def test_callable_exception_sanitized_and_unrelated_cases_continue(
    golden, make_execution
):
    attempted = []

    def execute(question):
        attempted.append(question)
        if len(attempted) == 1:
            raise RuntimeError("offline-sensitive-diagnostic")
        return make_execution("IT-002 is in progress.", calls=[])

    result = run_evaluation(golden, execute, cases=golden.cases[:2])
    assert len(attempted) == 2
    assert result.summary.execution_errors == 1
    assert "offline-sensitive-diagnostic" not in to_json(result)
    assert result.summary.attempted == 2
    assert exit_code(result) == 4


@pytest.mark.parametrize(
    "category",
    [
        "missing_credentials",
        "invalid_credentials",
        "unsupported_provider",
        "unavailable_model",
        "quota_exhausted",
        "rate_limit",
    ],
)
def test_systemic_failures_stop_remaining_cases(golden, make_execution, category):
    questions = []

    def execute(question):
        questions.append(question)
        return make_execution(
            None, status="failed", error_category=category, error_detail="Safe failure"
        )

    result = run_evaluation(golden, execute, cases=golden.cases[:3])
    assert len(questions) == 1
    assert result.stop_reason == category
    assert result.summary.total_selected == 3
    assert result.summary.attempted == 1
    assert result.summary.skipped == 2
    assert result.summary.task_success_denominator == 1
    assert result.summary.task_success_rate == 0
    assert all(case.outcome == "skipped" for case in result.cases[1:])


def test_non_systemic_timeout_continues(golden, make_execution):
    seen = []

    def execute(question):
        seen.append(question)
        return make_execution(None, status="failed", error_category="timeout")

    result = run_evaluation(golden, execute, cases=golden.cases[:2])
    assert len(seen) == 2 and result.summary.skipped == 0


def test_evaluator_exception_is_recorded(golden, make_execution):
    with patch(
        "agent_eval_lab.evaluation.runner.evaluate_answer",
        side_effect=RuntimeError("private evaluation detail"),
    ):
        result = run_evaluation(
            golden, lambda question: make_execution(), cases=golden.cases[:1]
        )
    assert result.summary.evaluation_errors == 1
    assert "private evaluation detail" not in to_json(result)
    assert result.summary.metrics["answer_correctness"].errors == 1
    assert result.summary.metrics["answer_correctness"].pass_rate is None
    assert result.summary.metrics["answer_correctness"].coverage == 0


def test_mixed_aggregation_and_missing_measurements(get_case, make_execution):
    good = evaluate_case(
        get_case(), make_execution(input_tokens=10, output_tokens=2, total_tokens=12)
    )
    bad = evaluate_case(get_case("details_001"), make_execution("IT-001 is closed."))
    inconclusive = evaluate_case(get_case(), make_execution("IT-001 might be open."))
    skipped = CaseEvaluationResult(
        case=get_case("multi_001"), metrics=[], outcome="skipped"
    )
    summary = aggregate([good, bad, inconclusive, skipped])
    assert summary.total_selected == 4 and summary.attempted == 3
    assert (
        summary.passed_tasks == summary.failed_tasks == summary.inconclusive_tasks == 1
    )
    assert summary.task_success_rate == pytest.approx(1 / 3)
    assert summary.conclusive_task_success_rate == 0.5
    assert summary.conclusive_task_denominator == 2
    answer = summary.metrics["answer_correctness"]
    assert answer.denominator == 2 and answer.pass_rate == 0.5
    assert answer.inconclusive == 1 and answer.coverage == pytest.approx(2 / 3)
    tokens = summary.efficiency["total_tokens"]
    assert tokens.measured_cases == 1 and tokens.missing_cases == 2
    assert tokens.total_recorded == tokens.mean == 12
    assert summary.efficiency["latency_seconds"].median == 0.1
    assert summary.by_category["ticket_status"].attempted == 2
    assert summary.by_category["multi_tool"].attempted == 0
    assert summary.by_category["multi_tool"].task_success_rate is None


def test_empty_summary_denominators():
    summary = aggregate([])
    assert summary.task_success_rate is None
    assert summary.metrics["trajectory"].pass_rate is None
    assert summary.metrics["trajectory"].coverage is None
    assert summary.efficiency["total_tokens"].total_recorded is None


def test_not_applicable_coverage_visible(get_case, make_execution):
    result = evaluate_case(
        get_case("ambiguous_001"), make_execution("Which ticket ID?", calls=[])
    )
    summary = aggregate([result])
    execution = summary.metrics["tool_execution"]
    assert execution.not_applicable == 1 and execution.denominator == 0
    assert execution.coverage_denominator == 1 and execution.coverage == 0
    assert summary.task_success_rate == 1


def test_output_directory_creation_and_existing_file_protection(
    tmp_path, golden, make_execution
):
    result = run_evaluation(
        golden, lambda question: make_execution(), cases=golden.cases[:1]
    )
    path = tmp_path / "results" / "run.json"
    write_result(result, path)
    original = path.read_bytes()
    assert json.loads(original)["summary"]["passed_tasks"] == 1
    with pytest.raises(FileExistsError):
        write_result(result, path)
    assert path.read_bytes() == original


def test_nonfinite_execution_evidence_is_not_serialized(get_case, make_execution):
    result = evaluate_case(get_case(), make_execution(latency_seconds=float("nan")))
    assert result.outcome == "evaluation_error"
    assert result.execution is None


def test_no_reference_generation_by_tools(get_case, make_execution):
    with patch(
        "langchain_core.tools.StructuredTool.invoke",
        side_effect=AssertionError("No tools during evaluation"),
    ):
        assert evaluate_case(get_case(), make_execution()).outcome == "passed"


def test_required_missing_metric_is_evaluation_error(get_case, make_execution):
    from agent_eval_lab.evaluation.evaluators import evaluate_task

    outcome, _ = evaluate_task(
        get_case(), make_execution(), [metric("trajectory", "pass", "test")], None
    )
    assert outcome == "evaluation_error"


def test_categorized_configuration_exception_stops_run(golden):
    class ConfigurationFailure(Exception):
        category = "missing_credentials"

    seen = []

    def execute(question):
        seen.append(question)
        raise ConfigurationFailure("private execution detail")

    result = run_evaluation(golden, execute, cases=golden.cases[:2])
    assert len(seen) == 1 and result.summary.skipped == 1
    assert result.stop_reason == "missing_credentials"
    assert "private execution detail" not in to_json(result)


def test_all_failed_tasks_keep_correct_primary_denominator(golden, make_execution):
    result = run_evaluation(
        golden,
        lambda question: make_execution("IT-001 is closed."),
        cases=golden.cases[:2],
    )
    assert result.summary.failed_tasks == 2
    assert result.summary.task_success_rate == 0
    assert result.summary.task_success_denominator == 2
