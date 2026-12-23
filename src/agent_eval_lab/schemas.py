"""Application-level execution records, independent of native model JSON mode."""

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue


class ToolCallRecord(BaseModel):
    """Requested order is distinct from the order of validated execution."""

    order: int
    call_id: str | None
    name: str | None
    arguments: dict[str, JsonValue] | str | None
    executed: bool = False
    execution_order: int | None = None
    status: Literal["requested", "running", "success", "failed", "rejected"] = (
        "requested"
    )
    result: JsonValue = None
    error_category: str | None = None
    error_detail: str | None = None


class ModelCallRecord(BaseModel):
    """One initiated LangChain model invocation, including failed attempts."""

    order: int
    latency_seconds: float = 0
    model_name: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ExecutionResult(BaseModel):
    """Serializable evidence, metrics and safe diagnostics for one execution."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str
    provider: str
    requested_model: str
    final_answer: str | None = None
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    model_calls: list[ModelCallRecord] = Field(default_factory=list)
    status: Literal["success", "failed", "limit_exceeded"] = "failed"
    error_category: str | None = None
    error_detail: str | None = None
    warnings: list[str] = Field(default_factory=list)
    latency_seconds: float = 0
    model_call_count: int = 0
    tool_call_count: int = 0
    requested_tool_call_count: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
