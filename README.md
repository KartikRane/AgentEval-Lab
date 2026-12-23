# AgentEval Lab

Reproducible foundations for evaluating LLM-powered agents in a simulated
enterprise IT support environment.

Agent demos can look convincing without showing whether their answers are correct,
which tools they used, or whether behavior remains reliable across repeated runs.
AgentEval Lab aims to make these questions measurable through controlled tasks,
synthetic data, explicit evaluators, and reproducible experiments.

## Current status: Phase 1A

Implemented: four synthetic tickets, three deterministic read-only LangChain tools,
typed optional configuration, an injectable LangChain agent factory, an offline
CLI, and automated tests. No provider has been selected. The CLI invokes tools
directly; it does not execute an LLM agent.

Planned: comparisons of fixed workflows, LangChain agents and custom LangGraph
workflows; task correctness, tool argument accuracy, trajectories, retrieval
quality, faithfulness, policy compliance, repeated-run reliability, latency,
tokens, cost, and experiment regressions. Benchmarking, evaluation, RAG, live LLM
execution, deployment, and benchmark metrics are not implemented.

## Stack and installation

Python 3.12, uv, LangChain 1.x, Pydantic 2, python-dotenv, pytest and Ruff.
Hatchling is the package build backend. The distribution is `agent-eval-lab`;
the import package is `agent_eval_lab`. The src layout exercises the installed
package instead of accidentally importing a repository-root module.

Install uv separately if it is unavailable; see the
[official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).
From the repository root:

```console
uv python install 3.12
uv sync --locked
uv run agent-eval-lab --help
uv run agent-eval-lab demo
uv run agent-eval-lab status IT-001
uv run agent-eval-lab details IT-002
uv run agent-eval-lab search open
```

uv creates `.venv` and installs the package, its runtime dependencies and the
default development group locally. `uv.lock` records resolved versions; commit it
with `pyproject.toml`. Initial setup needs network access to download Python and
packages. After installation, the tests and CLI require no network or API key.
For strictly cached execution, use `uv run --offline --locked ...`.

Example `status IT-001` output:

```json
{
  "ticket_id": "IT-001",
  "found": true,
  "status": "open"
}
```

`demo` returns JSON with `status`, `details`, and `search` results. Ticket IDs must
match `IT-NNN`; supported statuses are `open`, `in_progress`, and `resolved`.
A well-formed unknown ticket returns `found: false` and a null payload. Malformed
arguments raise Pydantic validation errors through `.invoke()`; the CLI renders
these as argument errors with exit code 2. Search results have stable ID order.
Each response owns its dictionaries, so editing returned data cannot alter tickets.

## Configuration and agent construction

No file, environment variable or secret is loaded at module import time.
`load_settings()` explicitly reads only `.env` in the current directory and then
overlays the environment. It never mutates the environment or searches parent
folders. Pass `env_file=None` to disable dotenv loading. Missing model metadata
defaults to `None`; empty strings are rejected. `.env.example` documents the two
optional variables `AGENT_EVAL_MODEL_PROVIDER` and `AGENT_EVAL_MODEL_ID`.

Copy `.env.example` to `.env` if needed. No API key is required. Model metadata is
reserved for Phase 1B and does not instantiate a provider in this phase.

`create_support_agent(model)` accepts an externally configured LangChain chat
model and returns a compiled graph from `create_agent`. A future caller must
supply a model supporting tool binding. The system prompt requires evidence,
honest reporting of missing tickets, and read-only behavior. A prompt alone is
not a policy guarantee; later phases will test compliance explicitly.

```mermaid
flowchart LR
    CLI[Offline CLI] --> Tools[Typed read-only tools]
    Model[Injected chat model] --> Factory[create_support_agent]
    Factory --> Graph[LangChain agent graph]
    Graph --> Tools
    Tools --> Data[Synthetic in-memory tickets]
```

The CLI and tools are usable independently of any model. LangChain's `@tool`
turns a typed function and its docstring into a model-visible tool schema;
`.invoke()` validates inputs. The factory composes model, tool registry and
system prompt. LangChain supplies the underlying LangGraph runtime transitively;
this phase does not implement a custom LangGraph workflow.

## Validation

```console
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run agent-eval-lab --help
uv run agent-eval-lab demo
```

Tests cover ticket existence, details, status filters, invalid arguments,
determinism, result isolation, configuration precedence, CLI behavior, and
construction of the actual agent graph with the expected registered tools. The
construction-only chat-model double raises if generation is attempted. These are
software correctness checks, not LLM evaluation results. Live tool selection,
model answers, provider compatibility and end-to-end agent behavior remain
unverified until a provider is chosen and execution is explicitly enabled.

See [the roadmap](docs/roadmap.md) for phase boundaries and learning goals.

## Validation status on the implementation machine

`uv sync` succeeded using CPython 3.12.13 and installed the editable package.
The lockfile resolved LangChain 1.7.1, Pydantic 2.14.4, python-dotenv 1.2.4,
pytest 9.2.0 and Ruff 0.17.8.

Windows Application Control subsequently blocked `.venv/Scripts/python.exe`
with OS error 4551. Consequently `uv run pytest`, both `uv run ruff` checks,
`uv run agent-eval-lab --help`, and `uv run agent-eval-lab demo` could not start.
No test pass count or observed CLI output is claimed. The JSON example above is
expected output from the implementation, not a captured successful execution.

Ruff's standalone executable did run successfully: `ruff check .` passed and
`ruff format --check .` reported all 11 Python files formatted. Once a Python
3.12 installation permitted by the machine's policy is available, rerun the
standard validation commands above. The security policy was left unchanged.

LangGraph and LangSmith libraries are transitive LangChain dependencies;
custom graph workflows, tracing and evaluation integrations were not added.
