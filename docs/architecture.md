# Agent Architecture and Implementation

## Overview

AgentEval Lab currently provides a bounded, observable LangChain agent over a
synthetic IT support environment. Its architecture separates provider setup,
agent construction, ticket tools, execution controls and public result schemas.
The deterministic evaluation package scores execution records against a versioned
golden dataset; live evaluation performance remains unverified. Four manually checked live scenarios are documented in
[Live Agent Smoke Tests](live-smoke-tests.md).

## System Architecture

| Module | Responsibility |
| --- | --- |
| `config.py` | Frozen typed settings, explicit configuration loading and secret exclusion |
| `models.py` | Groq model initialization and provider/credential validation |
| `agent.py` | Provider-independent LangChain graph construction and grounding prompt |
| `tools.py` | Synthetic ticket data and validated read-only tools |
| `schemas.py` | Execution, model-call and tool-call records |
| `runner.py` | Async graph invocation, per-run middleware, safeguards, correlation and metrics |
| `cli.py` | Offline commands, live-execution guard, readable/JSON output and exit codes |
| `evaluation/` | Reference datasets, shared matching, deterministic metrics, sequential orchestration, aggregation and reporting |

The model factory does not import ticket tools. The agent factory accepts an
externally configured chat model. The runner composes both and injects middleware;
the offline CLI can invoke the tools independently.

```mermaid
flowchart LR
    CLI[CLI] --> Offline[Local tool commands]
    Offline --> Tools[Validated ticket tools]
    CLI --> Guard[Live opt-in]
    Guard --> Settings[Typed settings]
    Settings --> Runner[Execution runner]
    Runner --> Factory[Groq model factory]
    Factory --> Model[Chat model]
    Runner --> Graph[LangChain graph with middleware]
    Graph --> Model
    Graph --> Tools
    Tools --> Data[Synthetic ticket data]
    Runner --> Records[ExecutionResult and metrics]
```

## Repository Structure

```text
AgentEval-Lab/
|-- README.md
|-- pyproject.toml
|-- uv.lock
|-- .python-version
|-- .env.example
|-- .gitignore
|-- datasets/
|   |-- README.md
|   `-- ticket_agent_v1.jsonl
|-- docs/
|   |-- architecture.md
|   |-- evaluation-methodology.md
|   |-- live-smoke-tests.md
|   `-- roadmap.md
|-- src/agent_eval_lab/
|   |-- __init__.py
|   |-- config.py
|   |-- tools.py
|   |-- models.py
|   |-- agent.py
|   |-- schemas.py
|   |-- evaluation/
|   |-- runner.py
|   `-- cli.py
`-- tests/
    |-- evaluation/
    |-- conftest.py
    |-- test_tools.py
    |-- test_config.py
    |-- test_agent.py
    |-- test_models.py
    |-- test_runner.py
    `-- test_cli.py
```

The src layout exercises the installed `agent_eval_lab` package instead of
accidentally importing a repository-root module. The distribution and entry point
are named `agent-eval-lab`. Hatchling builds the package; uv manages the environment
and lockfile. Environments, secrets, caches and build artifacts are excluded from Git.

## Configuration Management

`Settings` is a frozen Pydantic model. `load_settings()` applies precedence in this
order: defaults, the exact supplied dotenv file, then the environment. The default
file is `.env` in the current directory; parent directories are not searched.
Dotenv interpolation is disabled, and loading does not mutate `os.environ`.
`load_settings(None)` skips file loading; the optional `environ` mapping supports
controlled configuration in tests. No configuration is loaded at module import time.

Model provider and ID default to `None` in Settings. The model factory resolves
unset values to `groq` and `openai/gpt-oss-20b`. Empty model metadata is rejected.
Offline CLI commands do not load configuration, and live credentials are validated
only on the model initialization path.

Credentials use `SecretStr` fields excluded from settings representations and
serialization. Pydantic validation messages hide input values. Public execution
records and buffered trace data redact configured Groq and LangSmith credential
values. Provider errors use fixed diagnostic messages. This is not a general
secret detector: callers must not put arbitrary credentials in questions or tool
arguments. Raw message objects and arbitrary provider metadata are not serialized
into execution records.

The [configuration table](../README.md#configuration) lists every supported
environment variable. Request and execution timeouts are positive and limited to
300 and 600 seconds respectively; call caps are positive integers up to 100.
Output-token limits are integers from 1 to 8,192, and temperature ranges from 0 to 2.
The retry setting accepts only zero to preserve explicit attempt accounting.

## Model Provider Integration

`create_model(settings)` supports Groq through `ChatGroq` from `langchain-groq`.
Unsupported providers and missing or blank Groq keys produce safe configuration
errors. Construction initializes a client without invoking a model, probing the
key or discovering available models.

The factory propagates model ID, API key, temperature, request timeout and output
limit. It disables SDK retries and model caching. `parallel_tool_calls=false`
requests sequential tool use; `include_reasoning=false` requests omission of
reasoning content. No model-native structured-output mode or additional formatting
request is required. There is no fallback provider or automatic model substitution.

The configured model is served by Groq and needs `GROQ_API_KEY`, not OpenAI API
credits or `OPENAI_API_KEY`. Manual smoke tests verified the selected integration
for four requests; they do not guarantee future model availability or correctness.

Key resolved dependencies in `uv.lock` are:

| Dependency | Locked version | Purpose |
| --- | --- | --- |
| LangChain | 1.7.1 | Agent construction and tool abstractions |
| langchain-groq | 1.2.1 | ChatGroq integration |
| Groq SDK | 1.7.0 | Provider client and exception classification |
| LangSmith | 0.18.2 | Explicit tracing context and optional client |
| Pydantic | 2.14.4 | Input, configuration and execution schemas |
| python-dotenv | 1.2.4 | Explicit local configuration loading |
| pytest | 9.2.0 | Offline test suite |
| Ruff | 0.17.8 | Linting and formatting |

LangGraph is a transitive LangChain runtime dependency; no custom graph workflow
is implemented. LangSmith and the Groq SDK are direct dependencies because the
runner imports their APIs. They do not imply tracing transmission or live calls.

## LangChain Agent Construction

`create_support_agent(model, middleware=())` uses LangChain's `create_agent` API
and returns a compiled graph. It registers all three IT support tools. The system
prompt instructs the model to use available evidence, avoid invented ticket facts,
report missing information honestly, request clarification and remain read-only.

Dependency injection keeps provider-specific credentials outside the graph factory
and allows scripted chat models to exercise the actual agent loop offline.
The prompt guides behavior; explicit runtime controls enforce call limits.
A completed run is not proof of semantic answer correctness.

## Tool Definitions and Validation

The four fictional records have stable IDs and statuses:

| Ticket | Title | Status |
| --- | --- | --- |
| `IT-001` | VPN connection unavailable | `open` |
| `IT-002` | Laptop update stalled | `in_progress` |
| `IT-003` | Printer queue restored | `resolved` |
| `IT-004` | Shared folder access denied | `open` |

LangChain's `@tool` decorator exposes typed functions with descriptive docstrings.
Pydantic input schemas reject unexpected arguments. Ticket IDs must match `IT-NNN`;
status filters accept exactly `open`, `in_progress` or `resolved`.

| Tool | Input | Result |
| --- | --- | --- |
| `get_ticket_status` | `ticket_id` | ID, found flag and status or null |
| `get_ticket_details` | `ticket_id` | ID, found flag and ticket details or null |
| `search_tickets_by_status` | `status` | Status, count and matching ticket dictionaries |

A well-formed unknown ID returns `found=false`; malformed arguments fail validation.
Search results retain stable ticket-ID order. Returned dictionaries are independent
copies so changing a result cannot mutate the underlying data. There are no
external service connections, ticket mutations or database dependencies.

## Agent Execution Lifecycle

`run_agent()` is a synchronous facade over `arun_agent()`; async callers should
await the latter. The runner rejects empty questions. Without an injected model,
external execution requires `live=True`; the CLI additionally checks `--live`
before loading settings. Injected models are trusted Python objects, not a network
sandbox.

For each run, the runner creates an ExecutionResult, constructs or accepts a model,
creates fresh observer middleware, builds the graph and calls `ainvoke()` with a
HumanMessage. A graph deadline surrounds the async invocation. The observer
records model/tool events and prevents calls beyond the configured caps.

A successful execution requires a final AIMessage with nonempty text and no pending
tool calls. A response ending because of its output limit is classified as
truncated. Failures retain completed tool evidence and partial metrics. Finalization
marks unfinished calls failed or rejected, computes aggregates, and redacts
configured credentials before returning a JSON-serializable result.

## Message Flow

```mermaid
sequenceDiagram
    participant Caller
    participant Runner
    participant Agent
    participant Model
    participant Tools
    Caller->>Runner: Question and settings
    Runner->>Agent: ainvoke with HumanMessage
    loop Until final answer or execution stops
        Agent->>Model: SystemMessage and conversation
        Model-->>Agent: AIMessage
        opt Tool requested
            Agent->>Tools: Validate and execute through middleware
            Tools-->>Agent: ToolMessage with tool_call_id
        end
    end
    Agent-->>Runner: Final state or exception
    Runner-->>Caller: ExecutionResult
```

- `SystemMessage` carries instructions supplied by the graph factory.
- `HumanMessage` carries the application user's request.
- `AIMessage` contains a model-generated tool request or final answer.
- `ToolMessage` supplies a tool response linked to the model's request.

LangChain controls the loop; question text is not mapped to tools with hardcoded
routing rules. Observable tool messages are recorded, not hidden model reasoning.

## Tool-Call Correlation

The observer records model-generated calls before tool execution. Each request's
ID links it to a ToolMessage using `tool_call_id`. Missing or repeated IDs fail
safely rather than relying on positional matching.

Requested order and execution order are separate. A record identifies the tool,
arguments, whether execution began, status, result and safe error details.
Malformed tool JSON is retained as a rejected request with its available raw
argument string. Unknown tools and schema-invalid inputs do not execute.
A failed tool attempt that has passed validation counts as an execution.

An async lock serializes tool execution even if a model returns a batch. Excess
requests are rejected without running the handler. Completed evidence survives a
later provider error or limit violation. The schema supports sequential calls
without assuming parallel tool support.

## Structured Output Schemas

`ExecutionResult` is an application-level Pydantic schema, independent of native
model structured outputs. It adds no extra model invocation.

| Record | Fields and meaning |
| --- | --- |
| `ExecutionResult` | UUID run ID, question, provider, requested model, final answer, status, error category/detail, warnings, call records, counters, latency and nullable token aggregates |
| `ModelCallRecord` | Invocation order, wrapped-call latency, returned model name, finish reason and optional input/output/total usage |
| `ToolCallRecord` | Requested order, optional ID/name, dictionary or raw-string arguments, executed flag, execution order, status, result and error fields |

Execution status is `success`, `failed` or `limit_exceeded`. The final answer is
set only after successful completion. Tool statuses distinguish requested,
running, successful, failed and rejected calls; unfinished records are resolved
during finalization. Missing metadata stays optional rather than being invented.
The CLI supports readable text and `model_dump_json()` output.

## Execution Limits and Safeguards

Default controls are four model calls, four validated tool executions, a 30-second
provider request timeout, a 60-second graph deadline and 1,024 output tokens per
model call. Retries are fixed at zero so SDK retries cannot conceal HTTP attempts
inside one counted invocation. The factory disables caching for comparable
invocation accounting.

Model calls are counted before invoking the handler. Tool executions are counted
only after validating a registered tool's arguments, before running its handler.
The cap is checked before either operation. A graph recursion limit is a secondary
loop guard; it is not an exact model-call or tool-call count.

The deadline cancels async execution and does not forcibly terminate arbitrary
synchronous work. Current tools are small and local. Direct graph invocation
bypasses runner middleware unless supplied explicitly. Externally injected models
may have their own retries and caching; those remain the caller's responsibility.

Free-tier planning assumptions were 10 requests/minute, 100/day, 8,000 tokens/minute
and 200,000/day. These are historical planning values, not guaranteed provider
limits or runtime constants. Confirm account quotas and billing before live calls.
Several model requests may occur in one execution. The application does not
estimate cost or infer that an execution has zero monetary cost.

## Error Handling

Failures return structured categories and fixed diagnostic text instead of raw SDK
messages or response bodies. Partial records are retained when possible.

| Category group | Examples |
| --- | --- |
| Configuration and opt-in | Missing credentials, unsupported provider, missing live opt-in, invalid tracing configuration |
| Provider | Rejected credentials/access, unavailable model, bad request, explicit quota exhaustion, rate limit, connection failure, timeout |
| Model response | Invalid or missing final response, invalid tool JSON, duplicate/missing call IDs, output truncation |
| Tool execution | Unknown tool, invalid arguments, mismatched result ID, unexpected tool failure |
| Runtime control | Model-call cap, tool-call cap, graph deadline, unexpected construction/execution failure |

An explicit quota-exhaustion code is distinguished from a generic rate limit;
account state is not guessed from an ambiguous failure. Limit violations return
`limit_exceeded`. Optional trace-flush failure adds a warning without rewriting a
successful agent result as a model failure.

CLI exit codes are 0 for success, 1 for structured execution failure and 2 for
usage or configuration-loading errors. The no-live guard runs before loading `.env`.

## Token and Latency Measurement

`perf_counter()` supplies monotonic timing. Each initiated model invocation receives
one record, including failed attempts. Its latency includes wrapper/framework
overhead and is not pure provider computation time. Total runner latency includes
setup, graph processing, tools and optional trace flushing. The graph deadline
bounds the invocation rather than all setup and trace flushing.

Token accounting uses standardized `usage_metadata` when available. Provider
`token_usage` is a fallback; the two sources are never added together. Input,
output and total counts are aggregated once per model response. Each aggregate
field is null if any initiated call lacks that field, including failed attempts.
Known partial usage remains in per-call records; missing totals are not inferred
and absent usage is not reported as zero.

Input tokens include prompts and prior tool results. Provider output counts may
include internal reasoning tokens even though reasoning content is not retained.
Model-call count, executed-tool count and requested-tool count describe different
operations and are not interchangeable. The [smoke-test measurements](live-smoke-tests.md#token-usage-and-latency)
are a small operational sample, not a cost model or benchmark.

## Optional Observability

Local execution records are available independently of LangSmith. The runner
explicitly overrides ambient tracing settings. External transmission requires
`live=True`, `trace=True`, `LANGSMITH_TRACING=true` and a LangSmith key; the CLI
uses `--live` and `--trace` for those flags.

The tracing client hides inputs, outputs, metadata and runtime information and
redacts configured credential values in buffered payloads. This provides a minimal
structural trace while detailed tool records remain local. The tracing lifecycle
and sanitization are tested with mocks. **LangSmith trace delivery has not been
verified.** Check service quotas, billing and privacy requirements before opting in.

## Testing Strategy

The offline suite covers tool lookup, missing IDs,
details, status filters, invalid inputs, deterministic behavior, result isolation,
configuration precedence and validation, model construction and propagation,
agent registration, the actual model/tool loop, ID correlation, usage aggregation,
partial failures, exact call caps, redaction, tracing wiring and CLI behavior.

`tests/conftest.py` supplies a scripted chat model and an automatic fixture that
blocks socket connections and DNS resolution. No real API key is required.
The model double drives the real graph and tools instead of faking an evaluation
score. Software tests establish controlled application behavior; the four
[manual smoke tests](live-smoke-tests.md) establish limited live integration evidence.
Neither is a systematic benchmark. Evaluator tests additionally cover reference
validation, adversarial answers, one-to-one matching, task outcomes, denominators,
coverage, partial runs, safe JSON persistence and live-selection guards.
Commands are listed in
[Testing and Validation](../README.md#testing-and-validation).

## Deterministic Evaluation

The evaluation runner accepts only a question-to-ExecutionResult callable and keeps
references outside agent execution. It validates the full JSONL dataset before
selection, evaluates sequentially with one shared reference alternative per case,
and preserves per-metric uncertainty and errors. Primary task success uses attempted
cases as its denominator; efficiency and missing-data counts remain separate.
Live evaluation requires explicit bounded selection and disables tracing. It adds
no retries or provider-specific metric logic.

See [Deterministic Agent Evaluation](evaluation-methodology.md) for all metrics,
matching policy, answer-rule limitations, aggregation formulas and reproducibility.
The [dataset guide](../datasets/README.md) describes the 30 manually authored cases.
The earlier four smoke tests remain separate evidence, not evaluation-run results.

## Design Decisions and Trade-offs

- **Separate model setup and graph construction:** credentials and SDK choices
  remain outside tools and the graph factory; model injection enables offline tests.
- **Deterministic local tools:** stable synthetic data supports reproducible
  functional checks without databases or external ticket services.
- **Typed application records:** evidence and optional metadata remain inspectable
  without an additional formatting request or model-native JSON requirement.
- **Explicit live opt-in:** ordinary local commands need no secrets or provider
  calls, while live executions have a visible quota-consuming entry point.
- **Per-run async middleware:** fresh counters, serialized tools and cancellation
  control execution independently of prompt compliance.
- **Structured, sanitized errors:** safe categories preserve useful diagnostics
  and partial evidence while omitting raw provider details.
- **Minimal tracing payloads:** hiding remote content reduces exposure but also
  reduces the detail available in external traces.

## Current Limitations

The ticket environment is small and read-only. Four live scenarios do not establish
general model quality, reliability, comparative performance or production readiness.
A successful run status is not a correctness score. Async cancellation cannot
hard-stop arbitrary synchronous tools, and trusted injected models can perform
operations outside runner controls. Redaction covers configured credentials rather
than all possible secrets. LangSmith delivery is unverified.

Golden references and deterministic scoring are implemented, but no live dataset
evaluation or benchmark has been completed. Fixed-workflow baselines, repeated-run
benchmarks, RAG, persistent experiment storage, a results API/dashboard and delivery
infrastructure remain planned in the
[roadmap](roadmap.md).
