# AgentEval Lab

A reproducible foundation for evaluating LLM-powered agents in a simulated
enterprise IT support environment.

A convincing agent demo does not establish correct answers, appropriate tool use
or reliability. This project will compare fixed workflows, LangChain agents and
custom LangGraph workflows using controlled tasks and explicit evaluation evidence.

## Current status

- **Phase 1A:** complete. Four fictional tickets, three deterministic read-only
  tools, typed configuration, packaging and offline CLI commands are preserved.
- **Phase 1B:** implemented and validated offline. Groq model initialization,
  bounded LangChain execution, observable tool trajectories, typed JSON results,
  latency/token metrics, sanitized errors and optional tracing controls are added.
- **Awaiting authorization and verification:** the first live Groq smoke test.
  No provider request, key probe or model availability probe was made during
  implementation. LangSmith transmission has not been tested live either.
- **Planned:** evaluation and benchmark datasets, custom evaluators, LLM-as-a-judge,
  RAG, persistent experiment storage, FastAPI, a dashboard, Docker and CI/CD.
  No benchmark metrics or evaluation results are claimed.

## Installation in WSL Ubuntu

Use Python 3.12 and uv. Do not reuse the Windows `.venv`; Windows Application
Control previously blocked native execution. No Windows security changes are needed.

```bash
cd /mnt/c/Projects/LLM-Eval/AgentEval-Lab
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/agent-eval-lab"
uv sync --locked
uv run --locked agent-eval-lab --help
uv run --locked agent-eval-lab demo
uv run --locked agent-eval-lab status IT-001
uv run --locked agent-eval-lab details IT-002
uv run --locked agent-eval-lab search open
```

Install uv separately if it is unavailable; follow its
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/).
Initial dependency installation requires network access. The installed offline
commands and tests need no API keys. `uv run --offline --locked ...` additionally
requires uv to use only cached artifacts. Export `UV_PROJECT_ENVIRONMENT` in each
WSL shell used for this project.

The stack is Python 3.12, LangChain, Pydantic, python-dotenv, langchain-groq and
the Groq SDK, with pytest and Ruff for development and Hatchling for builds.
LangGraph is supplied by LangChain; there is no custom LangGraph workflow yet.
LangSmith is declared directly because the runner imports its tracing context and
client to explicitly control optional transmission.

## Architecture

```mermaid
flowchart LR
    CLI[CLI] --> Offline[Offline ticket commands]
    Offline --> Tools[Read-only ticket tools]
    CLI --> Guard[Explicit --live guard]
    Guard --> Config[Typed configuration]
    Config --> Models[ChatGroq factory]
    Models --> Runner[Bounded async runner]
    Runner --> Agent[LangChain create_agent]
    Agent --> Tools
    Tools --> Tickets[Synthetic in-memory tickets]
    Agent --> Model[Injected tool-capable model]
    Runner --> Result[Typed JSON result and local trajectory]
```

`config.py` loads settings, `models.py` initializes Groq, `agent.py` constructs a
provider-independent graph, `runner.py` applies execution controls and collects
results, `schemas.py` defines public records, and `cli.py` presents them.
The src package layout tests the installed package rather than a root-directory
module. See [the implementation report](docs/phase-1b-report.md) for a file guide.

## Configuration and credentials

No settings, secrets or requests are loaded at import time. Offline commands do
not load `.env`. On the explicitly enabled agent path, `load_settings()` reads
only the exact local `.env`, then overlays environment variables. It never searches
parent directories or mutates `os.environ`. Call `load_settings(None)` to skip
files when using the Python API. The actual user `.env` was neither inspected nor
modified during implementation.

`.env.example` contains placeholders. If you choose a local `.env`, keep it private;
the file is excluded from Git. Shell environment variables are another option.

| Variable | Default / behavior |
| --- | --- |
| `AGENT_EVAL_MODEL_PROVIDER` | Unset settings remain compatible with Phase 1A; live factory defaults to `groq` |
| `AGENT_EVAL_MODEL_ID` | Live factory defaults to `openai/gpt-oss-20b` |
| `GROQ_API_KEY` | Required only when constructing the live model |
| `AGENT_EVAL_MAX_MODEL_CALLS` | 4; positive, at most 100 |
| `AGENT_EVAL_MAX_TOOL_CALLS` | 4; positive, at most 100 |
| `AGENT_EVAL_REQUEST_TIMEOUT` | 30 seconds; provider request timeout |
| `AGENT_EVAL_EXECUTION_TIMEOUT` | 60 seconds; deadline around the graph invocation |
| `AGENT_EVAL_MAX_OUTPUT_TOKENS` | 1,024 per model call; at most 8,192 |
| `AGENT_EVAL_TEMPERATURE` | 0; between 0 and 2, without a determinism guarantee |
| `AGENT_EVAL_MAX_RETRIES` | 0; nonzero values are rejected in Phase 1B |
| `LANGSMITH_TRACING` | false; insufficient by itself to enable transmission |
| `LANGSMITH_API_KEY` | Optional unless tracing is explicitly requested |
| `LANGSMITH_PROJECT` | `agent-eval-lab` |

Secret fields use Pydantic `SecretStr`, are omitted from settings representations
and serialization, and configured credential values are redacted from execution
results. Errors use fixed diagnostic messages rather than raw provider bodies.
Raw message objects, reasoning fields and arbitrary response metadata are not
included in public results. Do not put credentials in natural-language questions.

## Groq and the free-tier constraint

The initial integration is `ChatGroq` from `langchain-groq`. The requested model is
**OpenAI GPT-OSS-20B served by Groq**, identifier `openai/gpt-oss-20b`.
This uses `GROQ_API_KEY`; it does not require OpenAI API credits or `OPENAI_API_KEY`.
Construction creates the client but does not invoke it or discover models.

The factory supplies the configured model, timeout, temperature and output limit,
disables retries and caching, and requests `parallel_tool_calls=false` and
`include_reasoning=false`. GPT-OSS uses `include_reasoning`, rather than the
`reasoning_format` parameter, to omit reasoning from the response. The application
collects observable tool events and final answers only.

Keep the Groq account on its Free plan and verify your actual account quotas before
manual execution. Published planning limits were 10 requests/minute, 100/day,
8,000 tokens/minute and 200,000/day. These are not permanent limits and are not
hardcoded into the application. One agent run can consume several model requests;
local call caps cannot guarantee account-level quota availability or billing status.
There are no paid fallbacks, automatic model switches, account upgrades, or cost
estimates. An execution is never labeled as having zero monetary cost.

Official references: [ChatGroq integration](https://docs.langchain.com/oss/python/integrations/chat/groq),
[Groq tool support](https://console.groq.com/docs/tool-use/overview),
[reasoning response options](https://console.groq.com/docs/reasoning), and
[rate limits](https://console.groq.com/docs/rate-limits).

## First manual live smoke test — awaiting your approval

The following instructions are prepared for manual execution after authorization.
The implementation agent has not run them. In WSL, set the key without putting its
value in command history or terminal output:

```bash
cd /mnt/c/Projects/LLM-Eval/AgentEval-Lab
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/agent-eval-lab"
uv sync --locked
export AGENT_EVAL_MODEL_PROVIDER=groq
export AGENT_EVAL_MODEL_ID=openai/gpt-oss-20b
export LANGSMITH_TRACING=false
read -rsp 'Groq API key: ' GROQ_API_KEY
printf '\n'
export GROQ_API_KEY
uv run --locked agent-eval-lab agent --live --json "What is the status of ticket IT-001?"
```

Expected, **unverified** behavior: the model requests a suitable ticket lookup,
the tool returns `open`, the final answer is grounded in that result, and the runner
reports the correlated calls and available usage. This is a smoke test, not a
benchmark. Account access, availability and real model behavior remain unverified.
Omit `--json` for readable output. Do not add `--trace` to this first smoke test.

Without `--live`, the CLI exits with code 2 before loading configuration or making
any request:

```bash
uv run --locked agent-eval-lab agent "What is the status of ticket IT-001?"
```

Exit codes: 0 for successful execution, 1 for a structured execution failure or
limit violation, and 2 for CLI usage or configuration-loading errors.

## Execution loop, messages and tool evidence

The system prompt asks for grounded, read-only answers and sequential tool use.
The runner creates a `HumanMessage`, invokes the graph asynchronously, and lets
the model choose tools; it does not route questions with keyword rules.

- `SystemMessage`: instructions supplied by the agent factory on model calls.
- `HumanMessage`: the user's request.
- `AIMessage`: a model response containing tool requests or a final answer.
- `ToolMessage`: a tool result linked to a model request by `tool_call_id`.

LangChain manages the model -> tools -> model loop. Per-run middleware observes
model responses and wraps actual tool execution. Each tool record includes its
requested order, ID, name, arguments, execution order, executed flag, status,
result and safe error fields. Results are correlated by ID, never by list position.
Missing/duplicate IDs fail safely. Malformed tool JSON remains observable as a
rejected request. Returned data is copied, preserving the read-only ticket state.

A lock serializes tool execution even if an injected model returns a batch.
Explicit counters prevent more than the configured number of model or validated
tool executions. A recursion limit is a secondary graph guard, not a substitute
for those counters. Invalid inputs and unknown tools are rejected without execution.
Limit failures preserve completed results and never become successful answers.

The request timeout applies to provider I/O; the graph deadline cancels async
execution. It does not forcibly kill arbitrary synchronous work. The supplied
local tools are small, deterministic and read-only. Adding slow or external tools
would require revisiting cancellation behavior. Use the runner for bounded
execution; directly invoking a separately constructed graph bypasses runner limits.

## Structured results and metrics

`ExecutionResult` is an application-level Pydantic record. No additional model call
or native structured-output mode is required.

| Fields | Meaning |
| --- | --- |
| `run_id`, `question`, `provider`, `requested_model` | Run identity and requested configuration |
| `status`, `final_answer` | `success`, `failed`, or `limit_exceeded`; answer only on success |
| `error_category`, `error_detail`, `warnings` | Safe failure information and optional tracing diagnostics |
| `tool_calls` | Requested/executed/rejected tool trajectory and correlated results |
| `model_calls` | Invocation order, returned model name, finish reason, latency and available usage |
| `model_call_count` | Initiated LangChain model invocations, including failed attempts |
| `tool_call_count`, `requested_tool_call_count` | Validated executions versus all observed requests |
| `latency_seconds` | Monotonic elapsed time for the runner, including setup and optional trace flushing |
| `input_tokens`, `output_tokens`, `total_tokens` | Complete aggregate usage, or null when unavailable |

Model-call latency measures the wrapped invocation, including framework overhead;
it is not pure provider computation time. Total agent latency also includes tools,
graph processing and setup. Input tokens include prompts and previous tool results;
output tokens are reported model generation usage. Provider-reported output tokens
may include internal reasoning tokens even though reasoning content is not collected.

Usage is read once per model response: standardized `usage_metadata` takes priority
over provider `token_usage`. The sources are never added together. Each aggregate
field is null if any initiated model call lacks that field, including failed calls.
Per-call records preserve known partial usage. Missing usage is never fabricated as
zero, and total tokens are not inferred when the provider omits them.

Errors distinguish missing/rejected credentials, unsupported provider, unavailable
model, explicit quota exhaustion, rate limits, connection failure, timeouts, invalid
responses, tool failures and call caps. A provider limit without an explicit quota
code remains a rate-limit error; the application does not guess the account state.

## Optional LangSmith tracing

The default and first smoke test transmit no traces. The runner explicitly disables
ambient tracing settings unless all of `--live`, `--trace`,
`LANGSMITH_TRACING=true`, and `LANGSMITH_API_KEY` are supplied.

After a separate decision to enable tracing in a later milestone, configure those
settings and add `--trace` to an explicitly authorized live command. No account or
paid service was created or enabled. Verify LangSmith quotas and billing first.
The client hides inputs, outputs, metadata and runtime information; configured
credentials are also redacted from buffered trace payloads. This deliberately
provides a minimal structural trace; the detailed trajectory remains in local
execution results. A failed trace flush produces a warning. Real delivery and
provider-specific trace behavior are unverified.

## Validation

Run in the WSL environment shown above:

```bash
uv sync --locked
uv run --locked pytest -v
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked agent-eval-lab --help
uv run --locked agent-eval-lab demo
uv run --locked agent-eval-lab agent --help
```

The regression baseline was **49 passing tests**. The expanded suite covers the
real agent loop using scripted chat models, all original tool behavior, limits,
partial failures, metrics, secret redaction, optional tracing wiring and CLI output.
A test-wide fixture blocks socket connections and DNS resolution; no real API key
is used. Mocked tracing tests do not send external traces. Dependency-injected
models are trusted Python objects, not a network sandbox outside the test suite;
callers must disable their own retries/caching for comparable accounting.

See the [Phase 1B report](docs/phase-1b-report.md) for actual final command results
and the [roadmap](docs/roadmap.md) for future scope. Passing offline tests verifies
application behavior against controlled responses, not Groq model quality or a
completed evaluation engine.
