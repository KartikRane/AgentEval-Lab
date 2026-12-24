# Live Agent Smoke Tests

## Objective

Verify that a live Groq-backed LangChain agent can select the expected read-only
ticket tools and return correct outcomes for four representative requests.
All four scenarios passed manual verification. This is a small functional
smoke-test sample, not a statistically representative benchmark.

## Test Environment

The documented development and offline validation environment is WSL Ubuntu with
Python 3.12.16 and uv 0.14.0, using an independent Linux virtual environment.
The retained live record contains scenario outcomes and aggregate measurements;
raw response payloads, complete trajectories, run IDs and execution timestamps are
not retained. It does not record every live runtime setting, so reproduction uses
the documented configuration below rather than claiming an identical environment.

Offline validation recorded 115 passing tests in 0.99 seconds, Ruff lint passing
and 19 Python files already formatted. That software-test result is separate from
the live observations below. See [Testing and Validation](../README.md#testing-and-validation).

## Model and Provider

| Setting | Value |
| --- | --- |
| Provider | Groq |
| Requested model | `openai/gpt-oss-20b` |
| Integration | `langchain-groq` / `ChatGroq` |
| Credential variable | `GROQ_API_KEY` |
| Tools | Local, deterministic and read-only |
| LangSmith trace delivery | Unverified |

The model is served by Groq and does not require OpenAI API credits. Verify the
account plan, active quotas and billing conditions before reproducing live calls.
No guarantee of permanently free usage is implied.

## Test Scenarios

| Scenario | Question | Expected tool | Expected outcome |
| --- | --- | --- | --- |
| Ticket status lookup | What is the status of ticket IT-001? | `get_ticket_status` | `open` |
| Ticket details retrieval | Give me the details of ticket IT-002. | `get_ticket_details` | Laptop update stalled, `in_progress` |
| Open-ticket search | Which tickets are currently open? | `search_tickets_by_status` | `IT-001` and `IT-004` |
| Missing-ticket handling | What is the status of ticket IT-999? | `get_ticket_status` | Ticket not found; lookup contract returns `found=false` |

## Execution Commands

Run from the repository root in **Bash in WSL Ubuntu**. The commands below are
reproduction instructions, not additional recorded executions. Each `--live`
command starts a separate request sequence and consumes available provider quota.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/agent-eval-lab"
uv sync --locked
export AGENT_EVAL_MODEL_PROVIDER=groq
export AGENT_EVAL_MODEL_ID=openai/gpt-oss-20b
export LANGSMITH_TRACING=false
read -rsp 'Groq API key: ' GROQ_API_KEY
printf '\n'
export GROQ_API_KEY
```

Choose the relevant scenario explicitly:

```bash
uv run --locked agent-eval-lab agent --live --json "What is the status of ticket IT-001?"
uv run --locked agent-eval-lab agent --live --json "Give me the details of ticket IT-002."
uv run --locked agent-eval-lab agent --live --json "Which tickets are currently open?"
uv run --locked agent-eval-lab agent --live --json "What is the status of ticket IT-999?"
```

Without `--live`, the CLI rejects agent execution before loading configuration.
Omitting `--json` selects readable output. The commands do not opt into LangSmith
transmission; tracing configuration alone does not establish delivery.

## Observed Results

| Scenario | Selected tool | Manually verified outcome | Execution latency (ms) | Total tokens | Result |
| --- | --- | --- | ---: | ---: | --- |
| Ticket status lookup | `get_ticket_status` | `open` | 383.78 | 811 | Passed |
| Ticket details retrieval | `get_ticket_details` | Laptop update stalled, `in_progress` | 365.95 | 876 | Passed |
| Open-ticket search | `search_tickets_by_status` | `IT-001` and `IT-004` | 644.60 | 951 | Passed |
| Missing-ticket handling | `get_ticket_status` | Ticket not found | 373.66 | 859 | Passed |

These are retained manual verification summaries, not verbatim model responses or
raw CLI transcripts. The missing-ticket outcome is consistent with the tool's
`found=false` contract; the full raw tool message is not part of this record.

## Tool-Call Behaviour

All four requests selected the expected ticket lookup or search tool. The
recorded sample contains eight model calls and four tool calls in aggregate.
No per-scenario model-call allocation is available; complete call IDs, arguments
and response trajectories are not retained.

The application's normal execution path allows the model to request a tool,
executes validated arguments and returns a ToolMessage linked by `tool_call_id`.
That implementation behavior is covered by offline tests and explained in
[Tool-Call Correlation](architecture.md#tool-call-correlation). It should not be
confused with a full retained trace of these live executions.

## Token Usage and Latency

| Measurement | Recorded value |
| --- | ---: |
| Successful executions | 4 |
| Model calls | 8 |
| Tool calls | 4 |
| Input tokens | 3,092 |
| Output tokens | 405 |
| Total tokens | 3,497 |
| Mean execution latency | Approximately 442 ms |

The scenario totals sum to `811 + 876 + 951 + 859 = 3,497` tokens, matching
`3,092 + 405 = 3,497` input-plus-output tokens. The arithmetic mean of the four
latencies is 441.9975 ms, rounded to approximately 442 ms.

These are execution latencies, not isolated model-call latencies. Input/output
breakdowns are available only in aggregate. Measurements do not establish monetary
cost or account billing status. See [Token and Latency Measurement](architecture.md#token-and-latency-measurement)
for usage aggregation and missing-metadata semantics.

## Limitations

Four manually checked requests provide preliminary functional verification only.
There is no repeated-run study, confidence interval, dataset-driven correctness
score, evaluator calibration or model comparison. These observations cannot
establish general accuracy, reliability, production readiness or benchmark
performance. Provider behavior and availability can change.

Raw outputs and complete trajectories are unavailable, so exact answers cannot be
quoted and the sample cannot be independently replayed from this summary alone.
LangSmith trace delivery remains unverified. No additional runs or measurements
are implied by the reproduction commands.

## Reproduction Instructions

1. Follow [Getting Started](../README.md#getting-started) and run the offline suite.
2. Confirm a Groq account with suitable quotas and configure the key privately.
3. Review the [execution settings](../README.md#configuration); defaults are four
   model calls, four tool executions, a 30-second request timeout, a 60-second graph
   deadline, 1,024 output tokens per call and zero retries.
4. Explicitly authorize each live execution, then choose a command above.
5. Inspect the final answer, selected tools, arguments, correlated results,
   execution status and available usage/latency. Keep any credentials private.
6. Record new observations separately from this four-run sample. Expect variation;
   a different response or latency does not rewrite the retained measurements.

See the [architecture](architecture.md) for runtime controls and the
[roadmap](roadmap.md) for planned systematic evaluation work.
