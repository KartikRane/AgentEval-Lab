# AgentEval Lab roadmap

Only Phase 1A is implemented. Later phases are a proposed sequence, not completed
features or a commitment to particular infrastructure.

| Phase | Scope | Learning goal / completion evidence |
| --- | --- | --- |
| 1A: Foundations | Python 3.12 and uv, synthetic read-only ticket tools, typed configuration, injectable agent factory, offline CLI and tests | Understand tool schemas, model injection, packaging and reproducible offline checks |
| 1B: First live agent | Choose a provider and integration package, validate configuration, explicitly opt into live execution, add a live CLI with timeouts and bounded execution | Understand messages, tool binding, model/tool loops and provider errors; manually verify a few ticket tasks with a stated spend limit |
| 2: Baselines and observability | Define task cases and a deterministic workflow baseline; introduce LangSmith tracing and inspect agent trajectories | Distinguish application tests from evaluation; inspect tool calls, latency and available usage metadata |
| 3: Evaluation and benchmarks | Version synthetic benchmark datasets, implement task/tool/policy evaluators, repeated runs, and calibrated LLM-as-a-judge where justified | Compare correctness and reliability without fabricating scores; document evaluator limitations |
| 4: Retrieval and graph comparisons | Add a synthetic knowledge base and RAG; compare a fixed workflow, a LangChain agent, and a custom LangGraph workflow | Evaluate retrieval quality, faithfulness, trajectory tradeoffs and reproducibility |
| 5: Experiment platform | Persist experiment configurations and results; expose FastAPI and a small dashboard for comparison and regressions | Learn API boundaries, result schemas, storage and honest reporting of tokens, latency and cost |
| 6: Delivery and reliability | Add Docker, CI/CD, deployment configuration and operational checks | Reproduce checks in CI, manage secrets and releases, document deployment and limitations |

## Phase 1B entry checklist

- Select a provider and model with tool-calling support before adding its SDK.
- Keep provider construction separate from the tools and factory.
- Decide how missing credentials and provider errors should be reported.
- Make live calls explicit; keep the default test suite offline and free of keys.
- Bound execution and timeouts and document expected spending before live runs.
- Verify a real tool round trip, an unknown ticket and a clarification case.
- Record observations honestly; do not describe successful demos as benchmarks.
