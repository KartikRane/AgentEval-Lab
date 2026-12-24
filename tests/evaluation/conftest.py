"""Controlled execution evidence for evaluator tests, never live benchmarks."""

import pytest

from agent_eval_lab.evaluation.dataset import default_dataset_path, load_dataset
from agent_eval_lab.schemas import ExecutionResult, ToolCallRecord


@pytest.fixture
def golden():
    return load_dataset(default_dataset_path())


@pytest.fixture
def get_case(golden):
    def lookup(identifier="status_001"):
        return next(
            case.model_copy(deep=True)
            for case in golden.cases
            if case.case_id == identifier
        )

    return lookup


@pytest.fixture
def make_execution():
    def build(answer="IT-001 is open.", calls=None, **changes):
        if calls is None:
            calls = [
                ToolCallRecord(
                    order=1,
                    call_id="fixture-call",
                    name="get_ticket_status",
                    arguments={"ticket_id": "IT-001"},
                    executed=True,
                    execution_order=1,
                    status="success",
                    result={"ticket_id": "IT-001", "found": True, "status": "open"},
                )
            ]
        fields = dict(
            question="fixture question",
            provider="offline",
            requested_model="fixture",
            final_answer=answer,
            status="success",
            tool_calls=calls,
            model_call_count=2,
            tool_call_count=sum(call.executed for call in calls),
            requested_tool_call_count=len(calls),
            latency_seconds=0.1,
        )
        fields.update(changes)
        return ExecutionResult(**fields)

    return build
