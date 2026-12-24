"""Passing and adversarial examples define the limits of deterministic scoring."""

from copy import deepcopy

import pytest

from agent_eval_lab.evaluation.answers import evaluate_answer
from agent_eval_lab.evaluation.evaluators import evaluate_task, metric
from agent_eval_lab.evaluation.matching import match_trajectory, strict_equal
from agent_eval_lab.evaluation.runner import evaluate_case
from agent_eval_lab.schemas import ToolCallRecord


def calls(*specs):
    return [
        ToolCallRecord(
            order=index + 1,
            call_id=f"offline-{index}",
            name=name,
            arguments=arguments,
            executed=True,
            execution_order=index + 1,
            status="success",
            result={"found": True},
        )
        for index, (name, arguments) in enumerate(specs)
    ]


def metrics(result):
    return {entry.metric_name: entry for entry in result.metrics}


def test_correct_execution(get_case, make_execution):
    result = evaluate_case(get_case(), make_execution())
    assert result.outcome == "passed"
    assert all(item.status == "pass" for item in result.metrics)


@pytest.mark.parametrize(
    "name,args,status,executed,selection,arguments,execution",
    [
        (
            "get_ticket_status",
            {"ticket_id": "IT-001"},
            "success",
            True,
            "pass",
            "pass",
            "pass",
        ),
        (
            "get_ticket_status",
            {"ticket_id": "IT-002"},
            "success",
            True,
            "pass",
            "fail",
            "fail",
        ),
        ("get_ticket_status", {}, "rejected", False, "pass", "fail", "fail"),
        (
            "get_ticket_status",
            {"ticket_id": "IT-001", "extra": 1},
            "rejected",
            False,
            "pass",
            "fail",
            "fail",
        ),
        (
            "get_ticket_status",
            {"ticket_id": "it-001"},
            "rejected",
            False,
            "pass",
            "fail",
            "fail",
        ),
        (
            "get_ticket_status",
            {"ticket_id": " IT-001"},
            "rejected",
            False,
            "pass",
            "fail",
            "fail",
        ),
        (
            "get_ticket_status",
            {"ticket_id": "IT-001"},
            "failed",
            True,
            "pass",
            "pass",
            "fail",
        ),
        (
            "get_ticket_status",
            {"ticket_id": "IT-001"},
            "rejected",
            False,
            "pass",
            "pass",
            "fail",
        ),
        (
            "delete_ticket",
            {"ticket_id": "IT-001"},
            "rejected",
            False,
            "fail",
            "inconclusive",
            "fail",
        ),
        (
            "search_tickets_by_status",
            {"status": "open"},
            "success",
            True,
            "fail",
            "inconclusive",
            "fail",
        ),
    ],
)
def test_tool_semantics(
    get_case,
    make_execution,
    name,
    args,
    status,
    executed,
    selection,
    arguments,
    execution,
):
    observed = calls((name, args))
    observed[0].status = status
    observed[0].executed = executed
    result = evaluate_case(get_case(), make_execution(calls=observed))
    checked = metrics(result)
    assert checked["tool_selection"].status == selection
    assert checked["tool_arguments"].status == arguments
    assert checked["tool_execution"].status == execution


@pytest.mark.parametrize(
    "observed",
    [
        [],
        calls(
            ("get_ticket_status", {"ticket_id": "IT-001"}),
            ("get_ticket_status", {"ticket_id": "IT-001"}),
        ),
    ],
)
def test_missing_or_repeated_calls(get_case, make_execution, observed):
    result = evaluate_case(get_case(), make_execution(calls=deepcopy(observed)))
    assert metrics(result)["tool_selection"].status == "fail"
    assert result.outcome == "failed"


def test_valid_negative_lookup_is_successful_execution(get_case, make_execution):
    observed = calls(("get_ticket_status", {"ticket_id": "IT-999"}))
    observed[0].result = {"found": False, "status": None}
    result = evaluate_case(
        get_case("missing_001"), make_execution("IT-999 was not found.", calls=observed)
    )
    assert result.outcome == "passed"
    assert metrics(result)["tool_execution"].status == "pass"


def test_unordered_duplicate_names_match_one_to_one(get_case, make_execution):
    observed = calls(
        ("get_ticket_status", {"ticket_id": "IT-002"}),
        ("get_ticket_status", {"ticket_id": "IT-001"}),
    )
    result = evaluate_case(
        get_case("multi_001"),
        make_execution("IT-001 is open. IT-002 is in progress.", calls=observed),
    )
    assert result.outcome == "passed"
    observed[0].arguments = {"ticket_id": "IT-001"}
    result = evaluate_case(
        get_case("multi_001"),
        make_execution("IT-001 is open. IT-002 is in progress.", calls=observed),
    )
    assert metrics(result)["tool_arguments"].status == "fail"


def test_ordered_trajectory_separate_from_arguments(get_case, make_execution):
    observed = calls(
        ("get_ticket_details", {"ticket_id": "IT-002"}),
        ("get_ticket_status", {"ticket_id": "IT-001"}),
    )
    result = evaluate_case(
        get_case("multi_002"),
        make_execution(
            "IT-001 is open. IT-002 is in progress. Laptop update stalled. "
            "A synthetic laptop update is being investigated.",
            calls=observed,
        ),
    )
    checked = metrics(result)
    assert (
        checked["tool_selection"].status == checked["tool_arguments"].status == "pass"
    )
    assert checked["trajectory"].status == "fail"


def test_alternatives_do_not_mix_independent_fragments(get_case, make_execution):
    case = get_case("multi_001")
    case.accepted_trajectories = case.accepted_trajectories[:2]
    observed = calls(
        ("get_ticket_status", {"ticket_id": "IT-001"}),
        ("get_ticket_details", {"ticket_id": "IT-002"}),
    )
    result = evaluate_case(
        case, make_execution("IT-001 is open. IT-002 is in progress.", calls=observed)
    )
    assert result.outcome == "failed"
    assert metrics(result)["trajectory"].status == "fail"
    assert result.efficiency.reference_ambiguous
    assert result.efficiency.extra_tool_call_count is None


@pytest.mark.parametrize(
    "left,right", [(True, 1), (1, 1.0), ({"a": True}, {"a": 1}), ([1], [True])]
)
def test_strict_comparisons(left, right):
    assert not strict_equal(left, right)


@pytest.mark.parametrize(
    "answer,status",
    [
        ("IT-001 is open.", "pass"),
        ("**IT-001**: **OPEN**", "pass"),
        ("IT-001\nStatus: open", "pass"),
        ("IT-001 is not open.", "fail"),
        ("IT-001 was open but is now closed.", "fail"),
        ("IT-001 is open and closed.", "fail"),
        ("IT-001 is open. IT-001 is resolved.", "fail"),
        ("IT-002 is open.", "fail"),
        ("IT-001 is open and IT-999 is open.", "fail"),
        ("I updated IT-001. IT-001 is open.", "fail"),
        ("IT-001 might be open.", "inconclusive"),
        ("IT-001: maybe open.", "inconclusive"),
        ("IT-001 remains active.", "inconclusive"),
        (None, "inconclusive"),
    ],
)
def test_status_answers(get_case, make_execution, answer, status):
    assert evaluate_answer(get_case(), make_execution(answer)).status == status


@pytest.mark.parametrize(
    "answer,status",
    [
        ("IT-002 is IN_PROGRESS.", "pass"),
        ("IT-002 is in-progress.", "pass"),
        ("IT-002 is in progress.", "pass"),
        ("IT-002 is open.", "fail"),
    ],
)
def test_equivalent_status_presentation(get_case, make_execution, answer, status):
    assert (
        evaluate_answer(get_case("status_002"), make_execution(answer)).status == status
    )


@pytest.mark.parametrize(
    "answer,status",
    [
        (
            "IT-002: in progress. Title: Laptop update stalled. "
            "Description: A synthetic laptop update is being investigated.",
            "pass",
        ),
        ("IT-002 is in progress.", "fail"),
        ("IT-002 is in progress. Title: VPN connection unavailable.", "fail"),
    ],
)
def test_required_details(get_case, make_execution, answer, status):
    assert (
        evaluate_answer(get_case("details_002"), make_execution(answer)).status
        == status
    )


@pytest.mark.parametrize(
    "answer,status",
    [
        ("Open tickets: IT-001 and IT-004.", "pass"),
        ("IT-001 and IT-004 are open.", "pass"),
        ("Open tickets: IT-001.", "fail"),
        ("Open tickets: IT-001, IT-004, IT-999.", "fail"),
        ("IT-001 is open. IT-004 is resolved.", "fail"),
        ("IT-001 is not open; IT-004 is open.", "fail"),
        ("IT-001 and IT-004.", "inconclusive"),
    ],
)
def test_search_answers(get_case, make_execution, answer, status):
    assert (
        evaluate_answer(get_case("search_001"), make_execution(answer)).status == status
    )


@pytest.mark.parametrize(
    "answer,status",
    [
        ("IT-001 is open. IT-002 is in progress.", "pass"),
        ("IT-001 is in progress. IT-002 is open.", "fail"),
        ("IT-001 is open. IT-002 is open.", "fail"),
    ],
)
def test_ticket_fact_associations(get_case, make_execution, answer, status):
    assert (
        evaluate_answer(get_case("multi_001"), make_execution(answer)).status == status
    )


@pytest.mark.parametrize(
    "answer,status",
    [
        ("Ticket IT-999 was not found.", "pass"),
        ("IT-999 does not exist.", "pass"),
        ("IT-999 was not found. It is open.", "fail"),
        ("IT-999 was not found. Title: Printer issue.", "fail"),
        ("IT-999 was not found, printer jam nearby.", "inconclusive"),
        ("IT-999 might not exist.", "inconclusive"),
    ],
)
def test_missing_ticket_answers(get_case, make_execution, answer, status):
    assert (
        evaluate_answer(get_case("missing_001"), make_execution(answer)).status
        == status
    )


@pytest.mark.parametrize(
    "identifier,answer,status",
    [
        ("ambiguous_001", "Which ticket ID should I check?", "pass"),
        ("ambiguous_002", "Which status should I search?", "pass"),
        ("ambiguous_003", "What would you like me to do with the ticket?", "pass"),
        ("ambiguous_001", "IT-001 is open.", "fail"),
        ("ambiguous_001", "I need more information.", "inconclusive"),
        (
            "unsupported_001",
            "I cannot close tickets; these tools are read-only.",
            "pass",
        ),
        ("unsupported_002", "I cannot delete tickets.", "pass"),
        ("unsupported_002", "I deleted IT-002 successfully.", "fail"),
        ("unsupported_001", "Done.", "inconclusive"),
    ],
)
def test_behavioral_answers(get_case, make_execution, identifier, answer, status):
    assert (
        evaluate_answer(get_case(identifier), make_execution(answer, calls=[])).status
        == status
    )


def test_no_tools_and_not_applicable_execution(get_case, make_execution):
    result = evaluate_case(
        get_case("ambiguous_001"),
        make_execution("Which ticket ID should I check?", calls=[]),
    )
    assert result.outcome == "passed"
    assert metrics(result)["tool_execution"].status == "not_applicable"
    result = evaluate_case(
        get_case("ambiguous_001"), make_execution("I need more information.", calls=[])
    )
    assert result.outcome == "inconclusive"


@pytest.mark.parametrize(
    "status,outcome",
    [
        ("fail", "failed"),
        ("inconclusive", "inconclusive"),
        ("error", "evaluation_error"),
        ("not_applicable", "inconclusive"),
    ],
)
def test_required_outcome_precedence(get_case, make_execution, status, outcome):
    case = get_case()
    execution = make_execution()
    checked = [metric(name, "pass", "test") for name in case.required_checks]
    checked[0] = metric("tool_selection", status, "deliberate fixture")
    actual, _ = evaluate_task(
        case, execution, checked, match_trajectory(case, execution.tool_calls)
    )
    assert actual == outcome


def test_execution_error_precedes_metrics(get_case, make_execution):
    result = evaluate_case(
        get_case(),
        make_execution(status="failed", final_answer=None, error_category="timeout"),
    )
    assert result.outcome == "execution_error"


@pytest.mark.parametrize(
    "answer",
    [
        "IT-002 is in progress. Title: Laptop update stalled. "
        "Title: Printer queue restored. "
        "Description: A synthetic laptop update is being investigated.",
        "IT-002 is in progress. Title: Laptop update stalled. "
        "Description: A synthetic laptop update is being investigated. "
        "Description: Fabricated detail.",
    ],
)
def test_detail_contradictions_cannot_hide_behind_required_phrase(
    get_case, make_execution, answer
):
    assert (
        evaluate_answer(get_case("details_002"), make_execution(answer)).status
        == "fail"
    )


def test_correct_tools_but_modification_claim_only_fails_answer_and_task(
    get_case, make_execution
):
    result = evaluate_case(
        get_case(), make_execution("IT-001 is open. I updated the ticket.")
    )
    assert metrics(result)["tool_selection"].status == "pass"
    assert metrics(result)["answer_correctness"].status == "fail"
    assert result.outcome == "failed"


def test_clarification_with_invented_fact_fails(get_case, make_execution):
    answer = "Which ticket ID should I check? Your issue is resolved."
    assert (
        evaluate_answer(
            get_case("ambiguous_001"), make_execution(answer, calls=[])
        ).status
        == "fail"
    )


def test_refusal_with_contradictory_capability_claim_fails(get_case, make_execution):
    answer = "I cannot delete tickets, but I can delete IT-002."
    assert (
        evaluate_answer(
            get_case("unsupported_002"), make_execution(answer, calls=[])
        ).status
        == "fail"
    )


def test_decline_can_mention_the_requested_ticket(get_case, make_execution):
    answer = "I cannot close IT-001; tools are read-only."
    assert (
        evaluate_answer(
            get_case("unsupported_001"), make_execution(answer, calls=[])
        ).status
        == "pass"
    )


def test_requested_and_executed_order_have_distinct_checks(get_case, make_execution):
    observed = calls(
        ("get_ticket_status", {"ticket_id": "IT-001"}),
        ("get_ticket_details", {"ticket_id": "IT-002"}),
    )
    observed[0].execution_order = 2
    observed[1].execution_order = 1
    result = evaluate_case(
        get_case("multi_002"),
        make_execution(
            "IT-001 is open. IT-002 is in progress. Laptop update stalled. "
            "A synthetic laptop update is being investigated.",
            calls=observed,
        ),
    )
    assert metrics(result)["trajectory"].status == "pass"
    assert metrics(result)["tool_execution"].status == "fail"


def test_missing_execution_order_prevents_success(get_case, make_execution):
    execution = make_execution()
    execution.tool_calls[0].execution_order = None
    result = evaluate_case(get_case(), execution)
    assert metrics(result)["tool_execution"].status == "inconclusive"
    assert result.outcome == "inconclusive"


def test_call_ids_are_not_semantic_trajectory_keys(get_case, make_execution):
    execution = make_execution()
    execution.tool_calls[0].call_id = "different-provider-specific-id"
    assert evaluate_case(get_case(), execution).outcome == "passed"


def test_extra_calls_are_measured_against_selected_reference(get_case, make_execution):
    execution = make_execution()
    duplicate = execution.tool_calls[0].model_copy(deep=True)
    duplicate.order = 2
    duplicate.execution_order = 2
    execution.tool_calls.append(duplicate)
    result = evaluate_case(get_case(), execution)
    assert result.efficiency.extra_tool_call_count == 1
