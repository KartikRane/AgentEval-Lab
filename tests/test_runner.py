"""Exercise the real create_agent loop and middleware with offline models."""

import json
from unittest.mock import patch

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import SecretStr

from agent_eval_lab.config import Settings
from agent_eval_lab.runner import run_agent
from agent_eval_lab.schemas import ExecutionResult


def tool_request(call_id="call-1", name="get_ticket_status", args=None, **kwargs):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": name,
                "args": {"ticket_id": "IT-001"} if args is None else args,
            }
        ],
        **kwargs,
    )


def usage(value=1):
    return {
        "input_tokens": 10 * value,
        "output_tokens": 2 * value,
        "total_tokens": 12 * value,
    }


def test_real_tool_round_trip_and_message_roles(model_factory):
    model = model_factory(
        responses=[
            tool_request(usage_metadata=usage()),
            AIMessage(
                content="IT-001 is open.",
                usage_metadata=usage(2),
                response_metadata={
                    "model_name": "returned-model",
                    "finish_reason": "stop",
                },
            ),
        ]
    )
    result = run_agent("What is the status of IT-001?", Settings(), model=model)
    assert result.status == "success"
    assert result.final_answer == "IT-001 is open."
    assert result.model_call_count == 2
    assert result.tool_call_count == result.requested_tool_call_count == 1
    call = result.tool_calls[0]
    assert call.call_id == "call-1"
    assert call.arguments == {"ticket_id": "IT-001"}
    assert call.result == {"ticket_id": "IT-001", "found": True, "status": "open"}
    assert call.executed and call.status == "success"
    assert call.order == call.execution_order == 1
    assert isinstance(model.seen[0][0], SystemMessage)
    assert isinstance(model.seen[0][-1], HumanMessage)
    response = next(m for m in model.seen[1] if isinstance(m, ToolMessage))
    assert response.tool_call_id == call.call_id
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (
        30,
        6,
        36,
    )
    assert result.model_calls[-1].model_name == "returned-model"
    assert result.latency_seconds >= sum(m.latency_seconds for m in result.model_calls)
    assert ExecutionResult.model_validate_json(result.model_dump_json()) == result


def test_multiple_sequential_calls(model_factory):
    model = model_factory(
        responses=[
            tool_request("a"),
            tool_request("b", "get_ticket_details", {"ticket_id": "IT-002"}),
            tool_request("c", "search_tickets_by_status", {"status": "resolved"}),
            AIMessage(content="The requested tickets have been checked."),
        ]
    )
    result = run_agent("Check tickets", Settings(), model=model)
    assert result.status == "success"
    assert result.model_call_count == 4
    assert result.tool_call_count == 3
    assert [c.call_id for c in result.tool_calls] == ["a", "b", "c"]
    assert [c.execution_order for c in result.tool_calls] == [1, 2, 3]
    assert result.tool_calls[1].result["ticket"]["ticket_id"] == "IT-002"
    assert result.tool_calls[2].result["count"] == 1


def test_unknown_ticket_is_valid_evidence(model_factory):
    model = model_factory(
        responses=[
            tool_request(args={"ticket_id": "IT-999"}),
            AIMessage(content="Ticket not found."),
        ]
    )
    result = run_agent("Find IT-999", Settings(), model=model)
    assert result.status == "success"
    assert result.tool_calls[0].result["found"] is False


@pytest.mark.parametrize("metadata", [{}, {"model_name": "model"}])
def test_missing_usage_is_null(model_factory, metadata):
    result = run_agent(
        "Hello",
        Settings(),
        model=model_factory(
            responses=[AIMessage(content="Hello", response_metadata=metadata)]
        ),
    )
    assert result.status == "success"
    assert result.input_tokens is result.output_tokens is result.total_tokens is None


def test_usage_fallback_without_double_counting(model_factory):
    provider_usage = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    model = model_factory(
        responses=[
            tool_request(
                usage_metadata=usage(),
                response_metadata={"token_usage": provider_usage},
            ),
            AIMessage(
                content="open", response_metadata={"token_usage": provider_usage}
            ),
        ]
    )
    result = run_agent("Status", Settings(), model=model)
    assert result.total_tokens == 24
    assert result.input_tokens == 20
    assert result.output_tokens == 4


def test_partial_usage_does_not_claim_complete_total(model_factory):
    model = model_factory(
        responses=[tool_request(usage_metadata=usage()), AIMessage(content="open")]
    )
    result = run_agent("Status", Settings(), model=model)
    assert result.total_tokens is None
    assert result.model_calls[0].total_tokens == 12
    assert result.model_calls[1].total_tokens is None


def test_model_limit_enforced_before_extra_model_request(model_factory):
    model = model_factory(
        responses=[tool_request(), AIMessage(content="must not execute")]
    )
    result = run_agent("Status", Settings(max_model_calls=1), model=model)
    assert result.status == "limit_exceeded"
    assert result.error_category == "model_call_limit"
    assert result.model_call_count == len(model.seen) == 1
    assert result.tool_call_count == 1
    assert result.tool_calls[0].status == "success"
    assert result.final_answer is None


def test_tool_limit_preserves_requested_and_executed_calls(model_factory):
    model = model_factory(responses=[tool_request("a"), tool_request("b")])
    result = run_agent("Status", Settings(max_tool_calls=1), model=model)
    assert result.status == "limit_exceeded"
    assert result.error_category == "tool_call_limit"
    assert result.model_call_count == 2
    assert result.tool_call_count == 1
    assert result.requested_tool_call_count == 2
    assert [c.status for c in result.tool_calls] == ["success", "rejected"]
    assert result.tool_calls[1].executed is False


def test_batch_cannot_bypass_tool_limit(model_factory):
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": str(i), "name": "get_ticket_status", "args": {"ticket_id": "IT-001"}}
            for i in range(3)
        ],
    )
    result = run_agent(
        "Status", Settings(max_tool_calls=1), model=model_factory(responses=[message])
    )
    assert result.status == "limit_exceeded"
    assert result.tool_call_count == 1
    assert result.requested_tool_call_count == 3
    assert result.tool_calls[0].status == "success"
    assert all(not c.executed for c in result.tool_calls[1:])
    assert all(c.status == "rejected" for c in result.tool_calls[1:])


@pytest.mark.parametrize(
    "args", [{"ticket_id": "bad"}, {}, {"ticket_id": "IT-001", "extra": True}]
)
def test_invalid_tool_arguments_are_not_executed(model_factory, args):
    result = run_agent(
        "Status", Settings(), model=model_factory(responses=[tool_request(args=args)])
    )
    assert result.status == "failed"
    assert result.error_category == "invalid_tool_arguments"
    assert result.tool_call_count == 0
    assert result.tool_calls[0].status == "rejected"


def test_unregistered_tool_rejected(model_factory):
    result = run_agent(
        "Status",
        Settings(),
        model=model_factory(responses=[tool_request(name="delete_ticket")]),
    )
    assert result.error_category == "unknown_tool"
    assert result.tool_call_count == 0
    assert not result.tool_calls[0].executed


def test_tool_exception_is_sanitized(model_factory):
    from langchain_core.tools import StructuredTool

    original = StructuredTool._run

    def broken(self, *args, **kwargs):
        if self.name == "get_ticket_status":
            raise RuntimeError("private internal diagnostic")
        return original(self, *args, **kwargs)

    with patch.object(StructuredTool, "_run", broken):
        result = run_agent(
            "Status", Settings(), model=model_factory(responses=[tool_request()])
        )
    assert result.error_category == "tool_execution"
    assert result.tool_calls[0].status == "failed"
    assert result.tool_call_count == 1
    assert "private internal diagnostic" not in result.model_dump_json()


@pytest.mark.parametrize(
    "message",
    [
        AIMessage(content=""),
        AIMessage(content="partial", response_metadata={"finish_reason": "length"}),
        AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "id": "bad",
                    "name": "get_ticket_status",
                    "args": "{",
                    "error": "parse",
                }
            ],
        ),
    ],
)
def test_invalid_model_responses(model_factory, message):
    result = run_agent("Status", Settings(), model=model_factory(responses=[message]))
    assert result.status == "failed"
    assert result.final_answer is None
    assert result.error_category in {
        "invalid_response",
        "truncated_response",
        "invalid_tool_arguments",
    }


def test_repeated_tool_ids_rejected(model_factory):
    result = run_agent(
        "Status",
        Settings(),
        model=model_factory(responses=[tool_request(), tool_request()]),
    )
    assert result.error_category == "invalid_response"
    assert result.tool_call_count == 1


def test_total_execution_timeout(model_factory):
    model = model_factory(responses=[AIMessage(content="too late")], delay=0.1)
    result = run_agent("Hello", Settings(execution_timeout=0.01), model=model)
    assert result.status == "failed"
    assert result.error_category == "timeout"
    assert result.model_call_count == 1
    assert result.total_tokens is None


def provider_exception(error_type, body=None):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    if error_type is groq.APIConnectionError:
        return error_type(request=request)
    if error_type is groq.APITimeoutError:
        return error_type(request=request)
    return error_type(
        "private provider diagnostic",
        response=httpx.Response(400, request=request),
        body=body,
    )


@pytest.mark.parametrize(
    "error_type,body,category",
    [
        (groq.AuthenticationError, None, "invalid_credentials"),
        (groq.PermissionDeniedError, None, "invalid_credentials"),
        (groq.NotFoundError, None, "unavailable_model"),
        (
            groq.BadRequestError,
            {"error": {"code": "model_decommissioned"}},
            "unavailable_model",
        ),
        (groq.BadRequestError, None, "provider_request"),
        (groq.RateLimitError, None, "rate_limit"),
        (
            groq.RateLimitError,
            {"error": {"code": "insufficient_quota"}},
            "quota_exhausted",
        ),
        (groq.APIConnectionError, None, "network"),
        (groq.APITimeoutError, None, "timeout"),
    ],
)
def test_provider_error_classification(model_factory, error_type, body, category):
    result = run_agent(
        "Status",
        Settings(),
        model=model_factory(responses=[provider_exception(error_type, body)]),
    )
    assert result.status == "failed"
    assert result.error_category == category
    assert result.model_call_count == 1
    assert result.total_tokens is None
    assert "private provider diagnostic" not in result.model_dump_json()


def test_live_guard_prevents_model_initialization():
    with patch("agent_eval_lab.runner.create_model") as factory:
        result = run_agent("Status", Settings())
    factory.assert_not_called()
    assert result.error_category == "live_required"


def test_missing_credentials_is_structured():
    result = run_agent("Status", Settings(), live=True)
    assert result.error_category == "missing_credentials"
    assert result.model_call_count == 0


def test_unsupported_provider_is_structured():
    result = run_agent("Status", Settings(model_provider="other"), live=True)
    assert result.error_category == "unsupported_provider"


def test_secrets_and_reasoning_excluded(model_factory):
    marker = "offline-redaction-marker"
    model = model_factory(
        responses=[
            AIMessage(
                content=f"Answer {marker}",
                additional_kwargs={"reasoning_content": "do not collect"},
                response_metadata={
                    "model_name": f"model-{marker}",
                    "private": "do not collect",
                },
            )
        ]
    )
    result = run_agent(
        f"Question {marker}", Settings(groq_api_key=SecretStr(marker)), model=model
    )
    encoded = result.model_dump_json()
    assert marker not in encoded
    assert "do not collect" not in encoded
    assert "[REDACTED]" in encoded
    assert json.loads(encoded)["status"] == "success"


def test_tracing_disabled_even_when_ambient_environment_enables_it(
    model_factory, monkeypatch
):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    with patch("agent_eval_lab.runner.Client") as client:
        result = run_agent(
            "Hello",
            Settings(langsmith_tracing=True),
            model=model_factory(responses=[AIMessage(content="Hello")]),
        )
    assert result.status == "success"
    client.assert_not_called()


@pytest.mark.parametrize(
    "live,enabled", [(False, False), (True, False), (False, True), (True, True)]
)
def test_tracing_needs_all_opt_ins_and_key(live, enabled):
    result = run_agent(
        "Status",
        Settings(
            langsmith_tracing=enabled, groq_api_key=SecretStr("offline-tracing-marker")
        ),
        live=live,
        trace=True,
    )
    assert result.status == "failed"
    assert result.model_call_count == 0
    assert result.error_category in {"live_required", "tracing_configuration"}


def test_empty_question_rejected(model_factory):
    model = model_factory(responses=[])
    result = run_agent("  ", Settings(), model=model)
    assert result.error_category == "invalid_input"
    assert not model.seen


def test_invalid_json_call_remains_observable(model_factory):
    marker = "offline-invalid-json-marker"
    message = AIMessage(
        content="",
        invalid_tool_calls=[
            {
                "id": "invalid-1",
                "name": "get_ticket_status",
                "args": "{" + marker,
                "error": "parse failure",
            }
        ],
    )
    result = run_agent(
        "Status",
        Settings(groq_api_key=SecretStr(marker)),
        model=model_factory(responses=[message]),
    )
    assert result.error_category == "invalid_tool_arguments"
    assert result.requested_tool_call_count == 1
    assert result.tool_call_count == 0
    assert result.tool_calls[0].call_id == "invalid-1"
    assert result.tool_calls[0].status == "rejected"
    assert marker not in result.model_dump_json()


def test_provider_failure_preserves_completed_tool_evidence(model_factory):
    model = model_factory(
        responses=[
            tool_request(usage_metadata=usage()),
            provider_exception(groq.RateLimitError),
        ]
    )
    result = run_agent("Status", Settings(), model=model)
    assert result.error_category == "rate_limit"
    assert result.model_call_count == 2
    assert result.tool_call_count == 1
    assert result.tool_calls[0].result["status"] == "open"
    assert result.total_tokens is None
    assert result.model_calls[0].total_tokens == 12


def test_unexpected_provider_metadata_is_ignored(model_factory):
    message = AIMessage(
        content="Hello",
        response_metadata={
            "model_name": {"unexpected": True},
            "token_usage": "unavailable",
        },
    )
    result = run_agent("Hello", Settings(), model=model_factory(responses=[message]))
    assert result.status == "success"
    assert result.model_calls[0].model_name is None
    assert result.total_tokens is None


def test_trace_wiring_and_flush_failure_are_safe(model_factory):
    from contextlib import nullcontext

    marker = "offline-trace-redaction-marker"
    settings = Settings(
        groq_api_key=SecretStr(marker),
        langsmith_api_key=SecretStr(marker),
        langsmith_tracing=True,
    )
    with (
        patch("agent_eval_lab.runner.Client") as constructor,
        patch(
            "agent_eval_lab.runner.tracing_context",
            side_effect=lambda **kwargs: nullcontext(),
        ) as context,
    ):
        constructor.return_value.flush.side_effect = RuntimeError(marker)
        result = run_agent(
            "Hello",
            settings,
            model=model_factory(responses=[AIMessage(content="Hello")]),
            live=True,
            trace=True,
        )
    assert result.status == "success"
    assert result.warnings == ["LangSmith trace delivery could not be confirmed."]
    assert marker not in result.model_dump_json()
    options = constructor.call_args.kwargs
    assert (
        options["hide_inputs"]
        is options["hide_outputs"]
        is options["hide_metadata"]
        is True
    )
    assert options["process_buffered_run_ops"]([{"error": marker}]) == [
        {"error": "[REDACTED]"}
    ]
    assert context.call_args_list[-1].kwargs["enabled"] is True
