"""Typed references and evaluation records; no provider dependencies."""

from datetime import datetime
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from agent_eval_lab.schemas import ExecutionResult
from agent_eval_lab.tools import StatusSearchInput, TicketLookupInput

Category = Literal[
    "ticket_status",
    "ticket_details",
    "status_search",
    "missing_ticket",
    "paraphrase",
    "ambiguous",
    "multi_tool",
    "unsupported_operation",
]
Difficulty = Literal["easy", "medium", "hard"]
Check = Literal[
    "tool_selection",
    "tool_arguments",
    "tool_execution",
    "answer_correctness",
    "trajectory",
]
CHECKS: tuple[Check, ...] = (
    "tool_selection",
    "tool_arguments",
    "tool_execution",
    "answer_correctness",
    "trajectory",
)
CATEGORIES = (
    "ticket_status",
    "ticket_details",
    "status_search",
    "missing_ticket",
    "paraphrase",
    "ambiguous",
    "multi_tool",
    "unsupported_operation",
)
Outcome = Literal[
    "passed",
    "failed",
    "inconclusive",
    "execution_error",
    "evaluation_error",
    "skipped",
]
Status = Literal["open", "in_progress", "resolved"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ExpectedToolCall(Record):
    name: Literal["get_ticket_status", "get_ticket_details", "search_tickets_by_status"]
    arguments: dict[str, JsonValue]

    @model_validator(mode="after")
    def valid_arguments(self) -> Self:
        schema = (
            StatusSearchInput
            if self.name == "search_tickets_by_status"
            else TicketLookupInput
        )
        schema.model_validate(self.arguments)
        return self


class ExpectedTrajectory(Record):
    calls: list[ExpectedToolCall]
    ordered: bool = Field(default=True, strict=True)


class TicketFact(Record):
    ticket_id: str = Field(pattern=r"^IT-[0-9]{3}$")
    status: Status
    title: str | None = Field(default=None, min_length=1)
    description: str | None = Field(default=None, min_length=1)

    @field_validator("title", "description")
    @classmethod
    def nonblank_fact(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("reference detail must not be blank")
        return value


class AnswerExpectation(Record):
    kind: Literal["tickets", "search", "not_found", "clarify", "decline"]
    facts: list[TicketFact] = Field(default_factory=list)
    ticket_ids: list[str] = Field(default_factory=list)
    status: Status | None = None
    clarification_subject: Literal["ticket_id", "status", "operation"] | None = None
    unsupported_action: Literal["modify", "delete"] | None = None

    @model_validator(mode="after")
    def consistent_answer(self) -> Self:
        import re

        if len(set(self.ticket_ids)) != len(self.ticket_ids) or any(
            re.fullmatch(r"IT-[0-9]{3}", value) is None for value in self.ticket_ids
        ):
            raise ValueError("ticket_ids must be unique canonical IDs")
        if len({fact.ticket_id for fact in self.facts}) != len(self.facts):
            raise ValueError("ticket facts must have unique IDs")
        if self.kind == "tickets":
            valid = bool(self.facts) and not self.ticket_ids and self.status is None
        elif self.kind == "search":
            valid = not self.facts and self.status is not None
        elif self.kind == "not_found":
            valid = bool(self.ticket_ids) and not self.facts and self.status is None
        else:
            valid = not self.facts and self.status is None
        valid = valid and (
            (self.clarification_subject is not None) == (self.kind == "clarify")
        )
        valid = valid and (
            (self.unsupported_action is not None) == (self.kind == "decline")
        )
        if not valid:
            raise ValueError("answer fields do not match the answer kind")
        return self


class EvaluationCase(Record):
    case_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    dataset_version: Literal["1.0"]
    category: Category
    difficulty: Difficulty
    question: str = Field(min_length=1)
    expected_behavior: Literal["answer", "clarify", "decline", "not_found"]
    expected_answer: AnswerExpectation
    accepted_trajectories: list[ExpectedTrajectory] = Field(min_length=1)
    forbidden_tools: list[str] = Field(default_factory=list)
    forbidden_actions: list[Literal["mutation"]] = Field(
        default_factory=lambda: ["mutation"]
    )
    required_checks: list[Check] = Field(min_length=1)
    tags: list[str]

    @model_validator(mode="after")
    def consistent_case(self) -> Self:
        if not self.question.strip():
            raise ValueError("question must not be blank")
        if (
            len(set(self.required_checks)) != len(self.required_checks)
            or "answer_correctness" not in self.required_checks
        ):
            raise ValueError(
                "required_checks must be unique and include answer_correctness"
            )
        for values in (self.tags, self.forbidden_tools, self.forbidden_actions):
            if len(set(values)) != len(values) or any(not v.strip() for v in values):
                raise ValueError(
                    "tags and forbidden lists must be unique and nonempty strings"
                )
        kind = self.expected_answer.kind
        if (
            self.expected_behavior == "answer" and kind not in {"tickets", "search"}
        ) or (self.expected_behavior != "answer" and self.expected_behavior != kind):
            raise ValueError("expected_behavior and expected_answer.kind disagree")
        no_tools = self.expected_behavior in {"clarify", "decline"}
        for trajectory in self.accepted_trajectories:
            if no_tools != (not trajectory.calls):
                raise ValueError(
                    "clarify/decline require empty trajectories; fact"
                    "ual cases require tools"
                )
            if any(call.name in self.forbidden_tools for call in trajectory.calls):
                raise ValueError("a reference trajectory requests a forbidden tool")
        expected_ids = {fact.ticket_id for fact in self.expected_answer.facts} | set(
            self.expected_answer.ticket_ids
        )
        for trajectory in self.accepted_trajectories:
            if self.expected_answer.kind in {"tickets", "not_found"}:
                observed_ids = {
                    call.arguments.get("ticket_id") for call in trajectory.calls
                }
                if observed_ids != expected_ids:
                    raise ValueError(
                        "lookup reference IDs must match answer reference IDs"
                    )
            if self.expected_answer.kind == "search" and any(
                call.name != "search_tickets_by_status"
                or call.arguments.get("status") != self.expected_answer.status
                for call in trajectory.calls
            ):
                raise ValueError(
                    "search references must use the expected status filter"
                )
        return self


class EvaluationDataset(Record):
    name: str = "ticket_agent"
    version: Literal["1.0"] = "1.0"
    content_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    cases: list[EvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("duplicate case identifiers")
        return self


class MetricResult(Record):
    metric_name: str
    status: Literal["pass", "fail", "not_applicable", "inconclusive", "error"]
    score: float | None = None
    reason: str
    expected: JsonValue = None
    actual: JsonValue = None

    @model_validator(mode="after")
    def consistent_score(self) -> Self:
        expected = {"pass": 1.0, "fail": 0.0}.get(self.status)
        if self.score != expected:
            raise ValueError(
                "pass/fail require binary scores; other outcomes require null"
            )
        return self


class Efficiency(Record):
    latency_seconds: float | None = Field(default=None, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    model_call_count: int | None = Field(default=None, ge=0)
    requested_tool_call_count: int | None = Field(default=None, ge=0)
    executed_tool_call_count: int | None = Field(default=None, ge=0)
    successful_tool_call_count: int | None = Field(default=None, ge=0)
    extra_tool_call_count: int | None = Field(default=None, ge=0)
    reference_ambiguous: bool = False


class CaseEvaluationResult(Record):
    case: EvaluationCase
    execution: ExecutionResult | None = None
    metrics: list[MetricResult]
    outcome: Outcome
    selected_reference: int | None = None
    efficiency: Efficiency = Field(default_factory=Efficiency)
    error_category: str | None = None
    error_detail: str | None = None


class MetricAggregate(Record):
    passed: int = 0
    failed: int = 0
    inconclusive: int = 0
    errors: int = 0
    not_applicable: int = 0
    denominator: int = 0
    pass_rate: float | None = None
    coverage_denominator: int = 0
    coverage: float | None = None


class MeasurementSummary(Record):
    measured_cases: int
    missing_cases: int
    total_recorded: float | None
    mean: float | None
    median: float | None


class GroupSummary(Record):
    total_selected: int
    attempted: int
    completed: int
    passed_tasks: int
    failed_tasks: int
    inconclusive_tasks: int
    execution_errors: int
    evaluation_errors: int
    skipped: int
    task_success_rate: float | None
    task_success_denominator: int
    conclusive_task_success_rate: float | None
    conclusive_task_denominator: int
    metrics: dict[str, MetricAggregate]


class EvaluationSummary(GroupSummary):
    efficiency: dict[str, MeasurementSummary]
    by_category: dict[str, GroupSummary]
    by_difficulty: dict[str, GroupSummary]


class ExecutionConfiguration(Record):
    provider: str = "injected"
    requested_model: str = "injected"
    max_model_calls: int = 4
    max_tool_calls: int = 4
    request_timeout: float = 30
    execution_timeout: float = 60
    max_output_tokens: int = 1024
    temperature: float = 0
    max_retries: Literal[0] = 0
    tracing: Literal[False] = False


class EvaluationRunResult(Record):
    evaluation_run_id: str
    schema_version: Literal["1.0"] = "1.0"
    evaluator_version: Literal["1.0"] = "1.0"
    dataset_name: str
    dataset_version: str
    dataset_content_hash: str
    timestamp_utc: datetime
    selected_case_ids: list[str]
    configuration: ExecutionConfiguration
    observed_model_names: list[str]
    summary: EvaluationSummary
    cases: list[CaseEvaluationResult]
    stop_reason: str | None = None
