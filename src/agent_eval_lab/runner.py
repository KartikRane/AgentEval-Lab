"""Bounded async graph execution with observable, sanitized evidence."""

import asyncio
import json
from collections.abc import Awaitable, Callable
from time import perf_counter
from typing import Any

import groq
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langsmith import Client, tracing_context
from pydantic import ValidationError

from agent_eval_lab.agent import create_support_agent
from agent_eval_lab.config import Settings
from agent_eval_lab.models import (
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    ModelConfigurationError,
    create_model,
)
from agent_eval_lab.schemas import ExecutionResult, ModelCallRecord, ToolCallRecord


class RunFailure(Exception):
    """A diagnostic whose message is safe for the CLI and traces."""

    def __init__(self, category: str, detail: str) -> None:
        self.category = category
        super().__init__(detail)


def _provider_failure(exc: Exception) -> RunFailure:
    """Classify exceptions without copying provider messages or response bodies."""
    if isinstance(exc, (groq.APITimeoutError, TimeoutError)):
        return RunFailure("timeout", "The provider request timed out.")
    if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return RunFailure(
            "invalid_credentials", "Groq rejected the credentials or access."
        )
    if isinstance(exc, groq.RateLimitError):
        body = exc.body if isinstance(exc.body, dict) else {}
        error = body.get("error", body)
        code = error.get("code") if isinstance(error, dict) else None
        if code in {
            "insufficient_quota",
            "quota_exceeded",
            "billing_hard_limit_reached",
        }:
            return RunFailure(
                "quota_exhausted", "The provider reported exhausted quota."
            )
        return RunFailure(
            "rate_limit", "Groq rejected the request due to a usage limit."
        )
    if isinstance(exc, groq.NotFoundError):
        return RunFailure(
            "unavailable_model", "The configured model was not available."
        )
    if isinstance(exc, groq.BadRequestError):
        body = exc.body if isinstance(exc.body, dict) else {}
        error = body.get("error", body)
        code = error.get("code") if isinstance(error, dict) else None
        if code in {"model_not_found", "model_decommissioned"}:
            return RunFailure(
                "unavailable_model", "The configured model was not available."
            )
        return RunFailure(
            "provider_request", "Groq rejected the request or tool response."
        )
    if isinstance(exc, (groq.APIConnectionError, ConnectionError, OSError)):
        return RunFailure("network", "The provider connection failed.")
    if isinstance(exc, ValidationError):
        return RunFailure("invalid_response", "The model returned an invalid response.")
    if isinstance(exc, groq.APIError):
        return RunFailure(
            "provider_error", "The provider failed to complete the request."
        )
    return RunFailure("model_error", "Model execution failed unexpectedly.")


def _redact(value: Any, settings: Settings) -> Any:
    """Remove configured credentials from nested public data and tracing payloads."""
    secrets = [
        key.get_secret_value()
        for key in (settings.groq_api_key, settings.langsmith_api_key)
        if key is not None and key.get_secret_value()
    ]
    if isinstance(value, str):
        for secret in sorted(secrets, key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, dict):
        return {_redact(k, settings): _redact(v, settings) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(item, settings) for item in value]
    return value


def _token(value: Any) -> int | None:
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else None
    )


class _ExecutionObserver(AgentMiddleware):
    """Per-run counters and records; instantiated anew for every execution."""

    def __init__(self, settings: Settings, result: ExecutionResult) -> None:
        self.settings = settings
        self.result = result
        self.tool_lock = asyncio.Lock()
        self.last_message: AIMessage | None = None

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        if len(self.result.model_calls) >= self.settings.max_model_calls:
            raise RunFailure("model_call_limit", "Maximum model calls reached.")
        record = ModelCallRecord(order=len(self.result.model_calls) + 1)
        self.result.model_calls.append(record)
        started = perf_counter()
        try:
            response = await handler(request)
        except Exception as exc:
            raise _provider_failure(exc) from None
        finally:
            record.latency_seconds = perf_counter() - started
        if len(response.result) != 1 or not isinstance(response.result[0], AIMessage):
            raise RunFailure(
                "invalid_response", "Expected one AIMessage from the model."
            )
        message = response.result[0]
        self.last_message = message
        metadata = message.response_metadata
        name = metadata.get("model_name")
        record.model_name = name if isinstance(name, str) else None
        reason = metadata.get("finish_reason")
        record.finish_reason = reason if isinstance(reason, str) else None
        # Prefer standardized usage; provider metadata is a fallback, never additive.
        usage = message.usage_metadata
        if usage is not None:
            record.input_tokens = _token(usage.get("input_tokens"))
            record.output_tokens = _token(usage.get("output_tokens"))
            record.total_tokens = _token(usage.get("total_tokens"))
        else:
            raw_usage = metadata.get("token_usage")
            usage = raw_usage if isinstance(raw_usage, dict) else {}
            record.input_tokens = _token(usage.get("prompt_tokens"))
            record.output_tokens = _token(usage.get("completion_tokens"))
            record.total_tokens = _token(usage.get("total_tokens"))
        known_ids = {call.call_id for call in self.result.tool_calls}
        invalid_ids = False
        for call in message.tool_calls:
            self.result.tool_calls.append(
                ToolCallRecord(
                    order=len(self.result.tool_calls) + 1,
                    call_id=call.get("id"),
                    name=call["name"],
                    arguments=call["args"],
                )
            )
            if not call.get("id") or call["id"] in known_ids:
                invalid_ids = True
            known_ids.add(call.get("id"))
        for call in message.invalid_tool_calls:
            self.result.tool_calls.append(
                ToolCallRecord(
                    order=len(self.result.tool_calls) + 1,
                    call_id=call.get("id"),
                    name=call.get("name"),
                    arguments=call.get("args"),
                    status="rejected",
                    error_category="invalid_tool_arguments",
                    error_detail="Model tool arguments were not valid JSON.",
                )
            )
        if message.invalid_tool_calls:
            raise RunFailure(
                "invalid_tool_arguments", "Model tool arguments were not valid JSON."
            )
        if invalid_ids:
            raise RunFailure("invalid_response", "Tool calls need unique nonempty IDs.")
        return response

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        # ToolNode may dispatch a batch concurrently; actual execution is serialized.
        async with self.tool_lock:
            call = next(
                c
                for c in self.result.tool_calls
                if c.call_id == request.tool_call["id"]
            )
            if self.result.tool_call_count >= self.settings.max_tool_calls:
                call.status = "rejected"
                call.error_category = "tool_call_limit"
                call.error_detail = "Maximum tool calls reached."
                raise RunFailure(call.error_category, call.error_detail)
            if request.tool is None:
                call.status = "rejected"
                call.error_category = "unknown_tool"
                call.error_detail = "The model requested an unregistered tool."
                raise RunFailure(call.error_category, call.error_detail)
            try:
                request.tool.args_schema.model_validate(request.tool_call["args"])
            except ValidationError:
                call.status = "rejected"
                call.error_category = "invalid_tool_arguments"
                call.error_detail = "Tool arguments did not match the input schema."
                raise RunFailure(call.error_category, call.error_detail) from None
            call.executed = True
            self.result.tool_call_count += 1
            call.execution_order = self.result.tool_call_count
            call.status = "running"
            try:
                response = await handler(request)
                if (
                    not isinstance(response, ToolMessage)
                    or response.tool_call_id != call.call_id
                ):
                    raise RunFailure(
                        "invalid_tool_result", "Tool result correlation failed."
                    )
                if response.status == "error":
                    raise RunFailure(
                        "tool_execution", "Tool execution returned an error."
                    )
                try:
                    call.result = (
                        json.loads(response.content)
                        if isinstance(response.content, str)
                        else response.content
                    )
                except json.JSONDecodeError:
                    call.result = response.content
                call.status = "success"
                return response
            except Exception as exc:
                failure = (
                    exc
                    if isinstance(exc, RunFailure)
                    else RunFailure(
                        "tool_execution", "The selected tool failed unexpectedly."
                    )
                )
                call.status = "failed"
                call.error_category = failure.category
                call.error_detail = str(failure)
                raise failure from None


def _finish(
    result: ExecutionResult, settings: Settings, started: float
) -> ExecutionResult:
    result.latency_seconds = perf_counter() - started
    result.model_call_count = len(result.model_calls)
    result.requested_tool_call_count = len(result.tool_calls)
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        values = [getattr(call, name) for call in result.model_calls]
        setattr(
            result,
            name,
            sum(values) if values and all(v is not None for v in values) else None,
        )
    for call in result.tool_calls:
        if call.status in {"requested", "running"}:
            call.status = "failed" if call.executed else "rejected"
            call.error_category = result.error_category or "execution_aborted"
            call.error_detail = "Execution ended before this tool call completed."
    return ExecutionResult.model_validate(
        _redact(result.model_dump(mode="json"), settings)
    )


async def arun_agent(
    question: str,
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    live: bool = False,
    trace: bool = False,
) -> ExecutionResult:
    """Execute with an injected model offline, or explicitly opt into live Groq.

    Supplying a model is a trusted dependency-injection interface, not a network
    sandbox. The CLI never accepts injected models. Tracing needs three opt-ins:
    live=True, trace=True, and LANGSMITH_TRACING=true plus its API key.
    """
    started = perf_counter()
    result = ExecutionResult(
        question=question,
        provider=settings.model_provider or DEFAULT_PROVIDER,
        requested_model=settings.model_id or DEFAULT_MODEL,
    )
    client = None
    try:
        if not question.strip():
            raise RunFailure("invalid_input", "Provide a nonempty question.")
        if model is None and not live:
            raise RunFailure(
                "live_required", "External execution requires explicit --live."
            )
        if trace and (not live or not settings.langsmith_tracing):
            raise RunFailure(
                "tracing_configuration",
                "Tracing requires --live and LANGSMITH_TRACING=true.",
            )
        with tracing_context(enabled=False):
            selected_model = model if model is not None else create_model(settings)
        if trace:
            if (
                settings.langsmith_api_key is None
                or not settings.langsmith_api_key.get_secret_value().strip()
            ):
                raise RunFailure(
                    "tracing_configuration", "Tracing requires LANGSMITH_API_KEY."
                )
            client = Client(
                api_key=settings.langsmith_api_key.get_secret_value(),
                hide_inputs=True,
                hide_outputs=True,
                hide_metadata=True,
                omit_traced_runtime_info=True,
                process_buffered_run_ops=lambda ops: _redact(ops, settings),
            )
        # Explicitly override ambient LANGSMITH_TRACING/LANGCHAIN_TRACING_V2.
        with tracing_context(
            enabled=trace, client=client, project_name=settings.langsmith_project
        ):
            observer = _ExecutionObserver(settings, result)
            graph = create_support_agent(selected_model, middleware=[observer])
            await asyncio.wait_for(
                graph.ainvoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={
                        "recursion_limit": 4
                        * (settings.max_model_calls + settings.max_tool_calls)
                        + 10
                    },
                ),
                timeout=settings.execution_timeout,
            )
            message = observer.last_message
            if message is None or message.tool_calls or not message.text.strip():
                raise RunFailure(
                    "invalid_response", "The model did not return a final text answer."
                )
            if message.response_metadata.get("finish_reason") == "length":
                raise RunFailure(
                    "truncated_response", "The model reached its output token limit."
                )
            result.final_answer = message.text
            result.status = "success"
    except ModelConfigurationError as exc:
        result.error_category, result.error_detail = exc.category, str(exc)
    except RunFailure as exc:
        result.error_category, result.error_detail = exc.category, str(exc)
        if exc.category in {"model_call_limit", "tool_call_limit"}:
            result.status = "limit_exceeded"
    except TimeoutError:
        result.error_category = "timeout"
        result.error_detail = "The total agent execution deadline was reached."
    except Exception:
        result.error_category = "execution_error"
        result.error_detail = "Agent construction or execution failed unexpectedly."
    finally:
        if client is not None:
            try:
                client.flush()
            except Exception:
                result.warnings.append(
                    "LangSmith trace delivery could not be confirmed."
                )
    return _finish(result, settings, started)


def run_agent(
    question: str,
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    live: bool = False,
    trace: bool = False,
) -> ExecutionResult:
    """Synchronous CLI facade; async callers should await arun_agent instead."""
    return asyncio.run(
        arun_agent(question, settings, model=model, live=live, trace=trace)
    )
