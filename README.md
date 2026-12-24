# AgentEval Lab

A reproducible evaluation and benchmarking platform for LLM-powered agents.

AgentEval Lab is under development. The current implementation runs a
LangChain tool-calling agent against a synthetic enterprise IT support environment
and records its tool use, answers and operational metrics. It also provides
local ticket commands that work without an LLM or API key.

The long-term goal is to compare fixed workflows, LangChain agents and custom
LangGraph workflows using controlled tasks and explicit evaluation evidence.
A deterministic reference-based evaluation framework is implemented. Its golden
dataset has not been executed against a live model; repeated-run and comparative
benchmark studies remain planned.

## Features

- LangChain-based agent with model-selected tools and a grounding system prompt.
- Three deterministic, read-only ticket tools over four fictional support records.
- Configurable Groq integration, defaulting to `openai/gpt-oss-20b`.
- Typed execution results with correlated tool requests, arguments and results.
- Model-call and tool-call counts, token usage and monotonic latency measurement.
- Explicit execution limits, request timeouts, an agent deadline and safe errors.
- Offline commands and network-blocked automated tests using controlled responses.
- A validated 30-case golden dataset and deterministic evaluation with explicit
  metric denominators, coverage and structured JSON results.
- Optional LangSmith tracing configuration; external trace delivery is unverified.

Four manual live smoke tests cover status lookup, details, open-ticket search and
missing-ticket handling. Their [recorded results](docs/live-smoke-tests.md) provide
limited integration evidence, not a statistically representative benchmark.

## Architecture

Model initialization is separate from provider-independent agent construction.
The runner supplies execution middleware, invokes the LangChain graph and returns
an application-level result with observable tool events and metrics.

```mermaid
flowchart LR
    CLI[CLI] --> Offline[Offline ticket commands]
    Offline --> Tools[Read-only ticket tools]
    CLI --> Guard[Explicit --live guard]
    Guard --> Config[Typed configuration]
    Config --> Runner[Bounded execution runner]
    Runner --> Factory[ChatGroq model factory]
    Factory --> Model[Configured chat model]
    Runner --> Agent[LangChain agent graph]
    Agent --> Model
    Agent --> Tools
    Tools --> Tickets[Synthetic tickets]
    Runner --> Result[Structured result and metrics]
```

See [Agent Architecture and Implementation](docs/architecture.md) for module
responsibilities, message flow, validation, execution controls and design trade-offs.

## Getting Started

Prerequisites: Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and Git. The project uses a src package layout and Hatchling for builds; uv manages
the locked dependencies and project environment.

The following commands use **Bash in WSL Ubuntu**. Use Linux uv and an independent
Linux virtual environment rather than reusing a Windows-created `.venv`.

```bash
git clone https://github.com/KartikRane/AgentEval-Lab.git
cd AgentEval-Lab
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/agent-eval-lab"
uv sync --locked
uv run --locked agent-eval-lab demo
```

For an existing checkout, start in its repository root and export
`UV_PROJECT_ENVIRONMENT` before running uv. Initial setup may download Python and
packages. The offline demonstration needs no API key or `.env` file. After setup,
`uv run --offline --locked ...` restricts uv to cached artifacts.

## Configuration

Settings are loaded explicitly. The live CLI reads `.env` in the current directory
and then overlays environment variables. Parent directories are not searched and
`os.environ` is not modified. Offline commands do not load `.env`.

Use the placeholders in [.env.example](.env.example) if creating a local
configuration file. Keep `.env` private and excluded from Git. Shell environment
variables are also supported.

| Environment variable | Default / requirement |
| --- | --- |
| `AGENT_EVAL_MODEL_PROVIDER` | Model factory defaults to `groq` when unset |
| `AGENT_EVAL_MODEL_ID` | Model factory defaults to `openai/gpt-oss-20b` when unset |
| `GROQ_API_KEY` | Required for live Groq model initialization |
| `AGENT_EVAL_MAX_MODEL_CALLS` | 4; integer from 1 to 100 |
| `AGENT_EVAL_MAX_TOOL_CALLS` | 4; integer from 1 to 100 |
| `AGENT_EVAL_REQUEST_TIMEOUT` | 30 seconds; positive, at most 300 |
| `AGENT_EVAL_EXECUTION_TIMEOUT` | 60 seconds; positive, at most 600 |
| `AGENT_EVAL_MAX_OUTPUT_TOKENS` | 1,024 per model call; integer from 1 to 8,192 |
| `AGENT_EVAL_TEMPERATURE` | 0; between 0 and 2, without a determinism guarantee |
| `AGENT_EVAL_MAX_RETRIES` | 0; nonzero values are rejected |
| `LANGSMITH_TRACING` | false; transmission also requires explicit CLI opt-in |
| `LANGSMITH_API_KEY` | Required only when tracing is explicitly requested |
| `LANGSMITH_PROJECT` | `agent-eval-lab` |

Credentials use `SecretStr`, are excluded from settings representations and
serialization, and are redacted from execution results. Provider errors use safe
messages rather than raw response bodies. Do not include credentials in questions.
See [configuration management](docs/architecture.md#configuration-management) for
Python API behavior and the boundaries of credential redaction.

## Running the Agent

These commands run local tools without external model requests:

```bash
uv run --locked agent-eval-lab --help
uv run --locked agent-eval-lab demo
uv run --locked agent-eval-lab status IT-001
uv run --locked agent-eval-lab details IT-002
uv run --locked agent-eval-lab search open
uv run --locked agent-eval-lab agent --help
```

For live execution, supply a Groq key and explicitly use `--live`. This model is
served by Groq; an `OPENAI_API_KEY` or OpenAI API credits are not required.
The following **Bash** setup reads a key without echoing it or putting its value in
shell history:

```bash
export AGENT_EVAL_MODEL_PROVIDER=groq
export AGENT_EVAL_MODEL_ID=openai/gpt-oss-20b
export LANGSMITH_TRACING=false
read -rsp 'Groq API key: ' GROQ_API_KEY
printf '\n'
export GROQ_API_KEY
```

Each command below starts a separate live execution and can consume provider quota.
Choose either readable terminal output or JSON output:

```bash
uv run --locked agent-eval-lab agent --live "What is the status of ticket IT-001?"
uv run --locked agent-eval-lab agent --live --json "What is the status of ticket IT-001?"
```

Without `--live`, the agent command exits with code 2 before loading configuration
or making an external model request. Exit code 0 indicates successful execution;
1 indicates a structured execution failure or limit violation; 2 indicates CLI
usage or configuration-loading errors.

Development targets Groq's available Free-plan quotas. Confirm the account plan,
current limits and billing conditions before live execution. One agent run can use
several model requests. Free access is not guaranteed permanently, and local
execution limits do not establish billing status. There are no paid fallback
providers, automatic model switches or cost estimates.

## Example Output

Abridged result summary from a verified live smoke test:

```text
Question: What is the status of ticket IT-001?
Selected tool: get_ticket_status
Verified outcome: open
Execution latency: 383.78 ms
Total tokens: 811
```

This summarizes the retained verification evidence. Verbatim model response text
and a raw CLI transcript are not available in that record. See
[Live Agent Smoke Tests](docs/live-smoke-tests.md#observed-results) for all four
observed scenarios and their measurements.

## Execution and Observability

LangChain manages a model -> tool -> model loop. A `HumanMessage` supplies the
request, the model receives a `SystemMessage` with instructions, an `AIMessage`
requests tools or answers, and each `ToolMessage` carries a correlated result.
Middleware records tool arguments, results and execution status without collecting
hidden reasoning.

Typed results distinguish requested tools from tools actually executed. Missing
token metadata remains `null`; standardized and provider-specific usage are never
double-counted. Total execution latency includes setup, tools and graph processing;
individual model-call latency includes framework overhead.

Call counters enforce the configured limits. Tool execution is serialized, and an
async deadline bounds the graph invocation. A recursion limit is a secondary guard.
LangSmith transmission additionally requires `--live`, `--trace`,
`LANGSMITH_TRACING=true` and a LangSmith key. Tracing is disabled by default;
[external trace delivery remains unverified](docs/architecture.md#optional-observability).

## Evaluating Agents

The evaluation package scores existing execution records against independent
references for tool selection, strict arguments, execution, factual answers,
trajectories and end-to-end task success. It also reports efficiency measurements
without mixing them into correctness. The [golden dataset](datasets/README.md)
contains 30 synthetic cases across eight categories.

Inspect references and plan runs offline, without credentials or model requests:

```bash
uv run --locked agent-eval-lab dataset validate
uv run --locked agent-eval-lab dataset summary
uv run --locked agent-eval-lab dataset show status_001
uv run --locked agent-eval-lab evaluate --dry-run
uv run --locked agent-eval-lab evaluate --dry-run --limit 3
```

For later explicit manual execution, choose a bounded live selection. These
examples are not recorded benchmark results and were not executed during
implementation:

```bash
uv run --locked agent-eval-lab evaluate --live --limit 3
uv run --locked agent-eval-lab evaluate --live --case-id status_001 --json
uv run --locked agent-eval-lab evaluate --live --category ticket_status --limit 3
uv run --locked agent-eval-lab evaluate --live --limit 3 --output results/run.json
```

Each selected case can make several model calls within the existing execution
limits. `--live` alone is rejected. Entire-dataset execution requires a separate
`--live --all` opt-in; it cannot be combined with filters. Evaluation disables
external tracing. JSON mode emits a machine-readable result; output files are
never silently overwritten. Local `results/` files are ignored by Git.

Metric pass rates use passes divided by passes plus failures, with denominators
and coverage shown. Primary task success is passed tasks divided by attempted
cases. Missing or inconclusive evidence cannot produce a passed task; missing
measurements remain null. See [evaluation methodology](docs/evaluation-methodology.md)
for matching, outcome precedence, formulas, safeguards and known answer-rule risks.

Evaluation exit codes are 0 for successful inspection/planning or all-passing
results, 2 for invalid input/configuration-loading/output errors, 3 for failed or
inconclusive tasks, and 4 for execution/evaluation errors or a systemic partial run.
No live golden-dataset performance has been verified.

## Testing and Validation

Run from the repository root in the configured WSL environment:

```bash
uv run --offline --locked pytest -v
uv run --offline --locked ruff check .
uv run --offline --locked ruff format --check .
```

The offline suite covers the agent and deterministic evaluation pipeline, with
Ruff linting and formatting checks. Scripted models exercise the real LangChain
graph and ticket tools. Controlled execution records cover passing, failing,
inconclusive and partial evaluation runs. A test-wide fixture blocks network
connections and DNS resolution.

Validation evidence has three distinct scopes:

- **Automated software tests:** validate deterministic tools, configuration,
  execution controls, accounting, evaluator semantics, aggregation, error handling
  and CLI behavior offline.
- **Manual live smoke tests:** four passing Groq scenarios; 8 model calls, 4 tool
  calls, 3,497 tokens and approximately 442 ms mean execution latency. See the
  [smoke-test record](docs/live-smoke-tests.md).
- **Reference-based evaluation:** implemented and validated with offline fixtures;
  no live golden-dataset run, repeated-run reliability study or comparative
  benchmark has been completed.

## Limitations

- The environment contains four synthetic tickets and three read-only tools.
- Live verification covers four requests; it does not establish general model
  accuracy, repeated-run reliability or production readiness.
- Model behavior, availability, token metadata and quotas depend on the provider.
- LangSmith trace delivery has not been verified.
- Async cancellation does not forcibly terminate arbitrary synchronous work.
- Injected models are trusted Python objects; direct graph invocation bypasses
  runner controls. Credential redaction does not discover arbitrary secrets.
- Deterministic answer rules are conservative and domain-specific; valid
  paraphrases can be rejected or marked inconclusive. The synthetic dataset does
  not establish broad generalization.
- Repeated/comparative benchmarks, RAG, persistent storage, APIs and deployment
  tooling remain planned.

## Roadmap

Planned work includes expanded task coverage, fixed-workflow baselines,
calibrated evaluators, repeated-run benchmarks, retrieval and custom graph comparisons,
experiment storage, a results API and dashboard, and reproducible delivery tooling.
See the [public roadmap](docs/roadmap.md) for capability status and dependencies.
