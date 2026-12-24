# Deterministic Agent Evaluation

## Objectives and Scope

The evaluation package compares observable agent execution against independently
authored references. It checks tool choice, arguments, execution, answer facts,
trajectory and end-to-end task success without calling another model.

The framework is implemented and tested offline. No live run of the golden dataset
has been performed. The four earlier [manual smoke tests](live-smoke-tests.md) are
separate integration evidence and are not evaluation-framework results.

## Golden Dataset Design

The [ticket dataset](../datasets/ticket_agent_v1.jsonl) contains 30 manually specified
synthetic cases around the four existing tickets and three read-only tools.
Dataset version `1.0` covers status retrieval (5), details (5), status search (4),
missing tickets (4), paraphrases (4), ambiguity (3), multiple tools (3) and
unsupported operations (2). Primary categories are exclusive; tags express overlap.
Difficulties are easy, medium and hard.

References specify answer facts, behavior (`answer`, `not_found`, `clarify` or
`decline`), accepted tool trajectories, forbidden actions and required checks.
They are static JSONL records: evaluators never invoke the ticket tools or the
agent to generate expected answers. Only the question is passed to the execution
callable. Reference expectations and labels remain outside the agent context.
The ordinary agent prompt is unchanged.

See the [dataset guide](../datasets/README.md) for the schema and authoring rules.

## Architecture and Execution

```mermaid
flowchart LR
    JSONL[Golden JSONL dataset] --> Validate[Validate all records]
    Validate --> Select[Select bounded cases]
    Select --> Question[Question only]
    Question --> Execute[Injected execution callable]
    Execute --> Evidence[Existing ExecutionResult]
    Select --> Reference[Independent reference expectations]
    Reference --> Match[Shared reference matcher]
    Evidence --> Match
    Match --> Checks[Deterministic evaluators]
    Checks --> Task[Strict task decision]
    Evidence --> Efficiency[Operational measurements]
    Task --> Summary[Aggregate counts and coverage]
    Efficiency --> Summary
    Summary --> Report[JSON or terminal output]
```

`evaluation/schemas.py` defines references and results; `dataset.py` validates and
selects cases; `matching.py` chooses references; `answers.py` and `evaluators.py`
score evidence; `runner.py` orchestrates sequential cases; `aggregation.py` computes
summaries; `reporting.py` serializes and persists results; `cli.py` presents them.
No external evaluation framework, provider registry or database is introduced.
The existing ExecutionResult is reused, not duplicated.

The library runner accepts a validated dataset and a trusted synchronous
`execute(question: str) -> ExecutionResult` callable. The live CLI adapts the
existing bounded agent runner, constructs a fresh agent execution per question,
disables tracing and does not carry conversation history between cases.
The evaluation orchestration itself is sequential and adds no concurrency or retries.

## Dataset Validation and Identification

Every nonempty JSONL record is validated with Pydantic; blank lines are rejected.
Validation rejects malformed JSON, duplicate JSON keys, non-finite numbers,
unknown versions/categories/checks, unexpected fields, invalid tool names or
arguments, inconsistent answer/behavior references, forbidden reference tools,
invalid no-tool trajectories and duplicate case IDs. Errors include line number
and a safe case identifier where available. No malformed case is silently skipped.
The complete dataset is validated before selection and before any live execution.

A SHA-256 digest identifies the exact file bytes, including whitespace. The default
dataset is located relative to the source checkout, independently of the current
working directory. It is not bundled as wheel package data: installed distributions
without the checkout must supply an explicit `--dataset PATH`.

## Shared Trajectory Matching

All tool-related checks use the same selected alternative. For each alternative,
the matcher performs one-to-one matching of exact name/argument pairs first, then
pairs remaining same-name calls for diagnostics. A call cannot satisfy two
reference calls. Duplicate names with different arguments are matched by content,
not solely by position.

Alternatives are ranked by this lexicographic policy:

1. Complete name/argument match under the alternative's ordering policy.
2. Number of exact name/argument pairs.
3. Number of same-name pairs.
4. Smallest difference between requested and reference lengths.

A remaining tie chooses the first dataset alternative deterministically and records
ambiguity. Extra-call measurement is omitted in a tie. Metrics never mix fragments
from different alternatives to manufacture success.

Requested calls are sorted by recorded `order`, including blocked and unsuccessful
requests. Provider call IDs do not affect semantic matching. Arguments compare
recursively with exact scalar types, casing, whitespace and keys; dictionary key
order is irrelevant. Boolean and integer values are distinct. No normalization is
applied beyond the actual tool input contract.

## Deterministic Checks

Every metric returns a stable name, status, nullable score, reason, expected and
actual evidence. Binary `pass` is 1.0 and `fail` is 0.0. `not_applicable`,
`inconclusive` and `error` have null scores.

| Metric | What it evaluates |
| --- | --- |
| `tool_selection` | Requested tool-name multiset against the selected reference, including multiplicity, missing/unexpected tools and forbidden requests; order and arguments are separate checks |
| `tool_arguments` | Strict one-to-one argument correctness for that reference; inconclusive if the required tool multiset is unavailable; pass for a correct empty trajectory |
| `tool_execution` | Exact required calls actually executed with success status and non-null results; checks execution-order evidence for ordered references |
| `answer_correctness` | Conservative factual or behavioral rules described below |
| `trajectory` | Requested names and arguments together, with exact order unless the alternative explicitly permits unordered calls |
| `task_success` | Strict decision combining successful execution, required checks and forbidden-action policy |

An unsuccessful or prevented request can have correct tool selection and arguments
while failing execution. A successful `found=false` lookup is valid execution, not
a runtime failure. When no tools are expected or requested, tool execution is not
applicable; this alone cannot make the task pass.

Requested order is checked by `trajectory`. For ordered references, successful
executions must also have known, increasing `execution_order` values. Missing
execution-order evidence makes tool execution inconclusive. This distinguishes
requested actions from actions that actually ran.

## Answer Correctness

The answer evaluator is a small rule system for this controlled domain, not a
semantic similarity model or comprehensive hallucination detector. It normalizes
Markdown emphasis, prose casing, whitespace and `in_progress` / `in-progress` /
`in progress` presentation. It does not compare complete natural-language answers
with brittle full-string equality.

Ticket answers must identify the expected tickets, associate clear current-status
assertions with each one, and include required title/description phrases. Explicit
negation, incompatible status assertions, incorrect associations, unexpected IDs,
contradictory labeled detail fields and modification claims fail. Required detail
phrases use normalized phrase matching; unsupported paraphrases can be rejected.
Uncertain or unrecognized status assertions are inconclusive.

Search answers must contain exactly the expected ticket-ID set with explicit
status context. Missing-ticket answers need an unambiguous negative lookup and
must not assign fabricated statuses or detail fields. Extra unverified prose in a
negative lookup can be inconclusive rather than accepted.

Clarification checks require a targeted request for a ticket ID, status or intended
operation without invented facts. Unsupported-operation checks recognize explicit
refusals and reject detected completion/capability claims for forbidden mutations.
These are limited heuristics. A recognized pattern is not proof of general meaning;
when evidence cannot be interpreted confidently, the metric is inconclusive.

## Task-Success Decision and Precedence

Each case declares required checks and must require answer correctness. Decisions
use this precedence:

1. `execution_error`: no valid execution result, or the agent did not complete with
   success (including timeout or execution-cap termination).
2. `evaluation_error`: a required metric is missing or has error status.
3. `failed`: a required metric fails, or a forbidden tool/action is detected,
   including a blocked forbidden request or a claimed mutation.
4. `inconclusive`: required evidence is inconclusive or unexpectedly not applicable.
5. `passed`: every required applicable check passes and execution succeeds.

The one permitted required not-applicable result is tool execution for a reference
with no expected calls and no actual calls. A correct answer with wrong tools fails;
a correct tool followed by a wrong answer fails. Efficiency is reported separately
and never averaged into correctness or used to turn a failed task into a pass.

## Aggregation, Denominators and Coverage

Case outcomes distinguish passed, failed, inconclusive, execution error, evaluation
error and skipped. A completed case means an execution returned success, regardless
of whether its task passed. An attempted case is any case sent to the execution
callable; skipped cases remain selected but are not attempted.

For each metric, report passes, failures, inconclusive outcomes, errors and
not-applicable counts. A missing metric on an attempted case counts as an error.

- Metric pass rate = `passes / (passes + failures)`.
- Metric rate denominator = `passes + failures`.
- Evaluation coverage = `(passes + failures) / attempted cases`.
- Coverage denominator = `attempted cases`, including inconclusive, error and
  not-applicable cases. These outcomes remain visible rather than disappearing.
- Primary task success rate = `passed tasks / attempted cases`.
- Conclusive task success rate = `passed tasks / (passed tasks + failed tasks)`,
  reported separately with its denominator.

A zero denominator produces null, never division by zero or a fabricated 0/1 rate.
Counts and metric rates are also grouped by primary category and difficulty.
There are no statistical significance or broad accuracy claims.

## Efficiency Measurements

Per-case measurements reuse execution latency, reported input/output/total tokens,
model invocations and observable requested/executed/successful tool counts.
Extra tool calls are `max(0, requested count - selected reference length)`;
this is a reference-policy length excess, not proof that each excess was inherently
unnecessary. If reference matching ties, the extra-call value is null.

For each measurement, summaries expose measured cases, missing cases, recorded
sum, mean and median. Null values are excluded from numeric calculations but their
counts remain visible. With no measurements, sum/mean/median are null. A token
sum with missing cases is only a recorded subtotal, not a complete run total.
Provider omissions remain null; no tokens or financial costs are estimated.

## Errors, Persistence and Reproducibility

Individual callable failures produce fixed sanitized diagnostics and do not stop
unrelated cases. Configuration failures, rejected credentials, unavailable models,
quota exhaustion and rate limits stop further execution; remaining cases are
recorded as skipped. Standardized exception categories are also honored. No raw
provider exception messages are retained by the evaluation runner.

JSON results contain a run UUID, UTC timestamp, schema/evaluator versions, dataset
name/version/content hash, selected IDs, allowlisted non-secret configuration,
observed model names, case references, actual execution evidence, metric reasons
and summaries. JSON encoding uses sorted keys and rejects NaN/Infinity. IDs and
timestamps intentionally vary per run; scoring identical evidence is deterministic.

`--output results/run.json` creates directories when persisting a result and opens
the destination exclusively. Existing files are checked before live execution and
never silently overwritten. Local `results/` outputs are ignored by Git. Avoid
writing generated evaluation artifacts into tracked dataset or documentation files.

## CLI Safety and Exit Codes

```bash
uv run --locked agent-eval-lab dataset validate
uv run --locked agent-eval-lab dataset summary
uv run --locked agent-eval-lab dataset show status_001
uv run --locked agent-eval-lab evaluate --dry-run --limit 3
```

Dataset commands require no credentials. Dry-run validates and lists the selected
IDs, categories, intended configuration and execution count, without scores or
performance results. Dry-run reads defaults and process variables, not `.env`.
Every command accepts an explicit dataset path after its subcommand.

Live evaluation requires `--live` plus `--limit` or explicit `--case-id` selection.
Category-only selection is insufficient. Running every case requires the separate
`--live --all` opt-in, which cannot be combined with filters. `--dry-run` and
`--live` are mutually exclusive. Each case can make several model requests and
retains ordinary execution limits/timeouts; evaluation does not add retries or
trace transmission. Account quotas and billing must be verified before manual use.

Exit codes are 0 for successful inspection/planning or all-passing evaluation,
2 for invalid inputs/configuration or output-file errors, 3 for task failures or
inconclusive tasks, and 4 for execution/evaluation errors or a systemic partial run.
JSON mode emits one JSON value on stdout; diagnostics go to stderr.

## Limitations and Future Extensions

The dataset is synthetic and narrow. Phrase and predicate rules can reject valid
paraphrases, misinterpret complex negation, or miss a contradiction outside the
recognized grammar. Exact detail requirements favor reproducibility over general
semantic coverage. Refusal and clarification checks are not a general policy judge.
References need review when ticket data, tool contracts or intended behavior change.

Offline fixtures validate software semantics, not real provider quality. No live
dataset evaluation or benchmark performance is claimed. LangSmith delivery remains
unverified. Repeated-run studies, baseline comparisons, calibrated model judges,
retrieval evaluation, multi-model comparisons and persistent experiment comparison
remain separate planned work in the [roadmap](roadmap.md).
