# AgentEval Lab roadmap

Phase 1A is complete and validated in WSL. Phase 1B is implemented and validated
offline; its first real Groq execution awaits explicit authorization. Later phases
are planned and have not been implemented.

| Phase | Scope | Status / learning evidence |
| --- | --- | --- |
| 1A: Foundations | Python 3.12 and uv, synthetic ticket tools, configuration, agent factory, offline CLI | Complete; original 49-test regression baseline passed in WSL |
| 1B: Agent execution | Groq ChatGroq with GPT-OSS-20B, guarded live CLI, injected offline execution, trajectories, typed results, metrics, limits, sanitized errors and optional tracing controls | Offline implementation validated; live provider behavior and LangSmith delivery unverified |
| 2: Baselines and observability | Task cases, fixed-workflow baseline, inspect authorized LangSmith traces and agent trajectories | Planned; distinguish application tests from evaluation and establish comparison methodology |
| 3: Evaluation and benchmarks | Versioned synthetic datasets, task/tool/policy evaluators, repeated runs and calibrated LLM-as-a-judge where justified | Planned; compare correctness and reliability without fabricated metrics |
| 4: Retrieval and graph comparisons | Synthetic knowledge base, RAG, fixed-workflow/LangChain/custom-LangGraph comparisons | Planned; measure retrieval quality, faithfulness and trajectory tradeoffs |
| 5: Experiment platform | Persistent experiment configurations/results, FastAPI and comparison dashboard | Planned; design storage/API boundaries and honest operational reporting |
| 6: Delivery and reliability | Docker, CI/CD, deployment configuration and operational checks | Planned; reproduce checks, manage secrets and releases, document limitations |

## Phase 1B live-verification gate

- Confirm the Groq account is on the Free plan and verify current account quotas.
- Configure GROQ_API_KEY locally without exposing it in output or Git.
- Obtain explicit authorization before the first live call.
- Run the exact manual smoke test in README, with LangSmith tracing disabled.
- Inspect the answer, actual tool request/result correlation and available usage.
- Record failures honestly; a successful smoke test is not a benchmark.
- Consider optional LangSmith transmission only after a separate quota/privacy decision.

Do not begin Phase 2 as part of the Phase 1B implementation.
