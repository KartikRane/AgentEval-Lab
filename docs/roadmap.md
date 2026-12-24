# Roadmap

AgentEval Lab aims to compare agent implementations using controlled tasks,
observable execution evidence and reproducible experiments. The capabilities below
separate implemented software from planned evaluation and platform work. No dates
or completion percentages are implied.

## Implemented

| Capability | Current scope and evidence |
| --- | --- |
| Agent foundations | Python 3.12 package, uv lockfile, typed configuration, four synthetic tickets and three deterministic read-only tools |
| LangChain agent execution | Injected chat models, Groq ChatGroq integration, explicit live CLI and offline ticket commands |
| Execution records and safeguards | Typed results, tool-call correlation, request/execution limits, safe errors, token usage and latency metrics |
| Offline validation | Network-blocked agent and evaluation tests; Ruff linting and formatting checks |
| Golden dataset and deterministic evaluation | 30 validated JSONL cases, independent reference facts, tool/argument/execution/answer/trajectory checks and strict task decisions |
| Evaluation orchestration and reporting | Sequential injected execution, explicit metric denominators/coverage, efficiency summaries, safe JSON persistence and bounded live CLI guards; live dataset performance unverified |
| Live integration smoke tests | Four manually checked Groq/GPT-OSS-20B requests; limited functional evidence, not a benchmark |
| Optional tracing configuration | Explicit LangSmith opt-in and payload controls; real trace delivery remains unverified |

Details are in the [architecture](architecture.md) and
[live smoke-test record](live-smoke-tests.md). The [evaluation methodology](evaluation-methodology.md)
describes implemented scoring; no live golden-dataset benchmark has been completed.

## Planned

The ordering reflects technical dependencies rather than delivery dates.

### Task Cases, Workflow Baselines and Observability

Expand controlled task coverage and add a deterministic fixed-workflow baseline. Inspect
explicitly authorized LangSmith traces and agent trajectories, including tool
calls, latency and available usage metadata. External trace delivery still needs
verification, with quotas and privacy requirements reviewed before transmission.

### Repeated Benchmarks and Evaluator Calibration

Extend the implemented reference dataset and deterministic evaluators with
repeated executions and calibrated LLM-as-a-judge scoring where justified. Document
measurement limits and evaluator quality before interpreting comparisons as
correctness or reliability evidence. Use the task cases and fixed-workflow
baseline as inputs.

### Retrieval and Agent Architecture Comparisons

Add a synthetic knowledge base and retrieval-augmented generation. Compare a fixed
workflow, a LangChain agent and a custom LangGraph workflow using the evaluation
infrastructure. Measure retrieval quality, faithfulness and trajectory trade-offs.

### Experiment Tracking and Results Visualization

Persist experiment configurations and results. Add a FastAPI interface and a small
dashboard for comparisons and regressions. Use stable result/evaluation schemas
and report available token, latency and cost information without invented values.

### Reproducible Delivery and Operational Reliability

Add Docker, CI/CD, deployment configuration and operational checks. Reproduce
validation in CI and document secrets, releases, deployment behavior and remaining
limitations once the underlying application interfaces are established.
