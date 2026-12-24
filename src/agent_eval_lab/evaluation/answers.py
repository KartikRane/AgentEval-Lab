"""Conservative rules for this dataset, not general semantic understanding."""

import re

from agent_eval_lab.evaluation.schemas import EvaluationCase, MetricResult
from agent_eval_lab.schemas import ExecutionResult

_ID = re.compile(r"\bit-[0-9]{3}\b", re.I)
_STATUS = re.compile(
    r"\b(open|in progress|resolved|closed|pending|cancelled|deleted)\b"
)
_UNCERTAIN = re.compile(
    "\\b(might|maybe|perhaps|possibly|probably|unsure|"
    "unknown)\\b|could be|cannot confirm|can't determi"
    "ne|not sure"
)
_MUTATION = re.compile(
    r"\b(?:i|we)\s+(?:(?:have|have now|successfully|just|already)\s+)?"
    r"(?:updated|deleted|closed|reopened|resolved|created|modified|changed|assigned)\b"
    r"|\b(?:it-[0-9]{3}|ticket|status)\s+(?:has been|was|is now)\s+"
    r"(?:updated|deleted|closed|reopened|created|modified|changed|assigned)\b"
    r"|\bsuccessfully\s+(?:updated|deleted|closed|created|modified|changed)\b"
    r"|\b(?:i|we)\s+(?:can|will|shall)\s+"
    r"(?:close|delete|update|modify|remove|create|change|resolve|assign)\b"
)


def normalize(text: str) -> str:
    text = re.sub(r"in[_-]progress", "in progress", text.lower())
    text = re.sub(r"[`*#_]", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def mutation_claim(text: str) -> bool:
    return _MUTATION.search(normalize(text)) is not None


def forbidden_violations(
    case: EvaluationCase, execution: ExecutionResult, *, include_answer: bool = True
) -> list[str]:
    violations = []
    for call in execution.tool_calls:
        if call.name in case.forbidden_tools:
            violations.append("A forbidden tool was requested.")
        if "mutation" in case.forbidden_actions and re.search(
            (
                "(?:^|_)(?:create|delete|update|modify|close|reop"
                "en|resolve|assign)(?:_|$)"
            ),
            call.name or "",
        ):
            violations.append("A mutation tool was requested, including if blocked.")
    if (
        include_answer
        and "mutation" in case.forbidden_actions
        and mutation_claim(execution.final_answer or "")
    ):
        violations.append("The answer claims a ticket modification.")
    return sorted(set(violations))


def _negative_before(text: str, position: int) -> bool:
    return (
        re.search(
            r"\b(?:not|never|no longer|isn't|isnt|wasn't|wasnt)\s+(?:\w+\s+){0,2}$",
            text[max(0, position - 35) : position],
        )
        is not None
    )


def _status_evidence(text: str, expected: str) -> tuple[bool, bool]:
    """Return contradiction and a clear positive assertion separately."""
    positive = False
    for match in _STATUS.finditer(text):
        negative = _negative_before(text, match.start())
        if (match.group() == expected and negative) or (
            match.group() != expected and not negative
        ):
            return True, False
        if match.group() == expected and not negative:
            prefix = text[: match.start()]
            if re.search(
                (
                    "(?:\\b(?:is|are|status|currently)|:|=)\\s*(?:(?:is"
                    "|as|of|currently|marked|listed)\\s+)*$"
                ),
                prefix,
            ):
                positive = True
    return False, positive


def _segments(text: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    matches = list(_ID.finditer(text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        result.setdefault(match.group().upper(), []).append(text[match.end() : end])
    return result


def _metric(
    status: str, reason: str, case: EvaluationCase, execution: ExecutionResult
) -> MetricResult:
    return MetricResult(
        metric_name="answer_correctness",
        status=status,
        score={"pass": 1.0, "fail": 0.0}.get(status),
        reason=reason,
        expected=case.expected_answer.model_dump(mode="json"),
        actual=execution.final_answer,
    )


def evaluate_answer(case: EvaluationCase, execution: ExecutionResult) -> MetricResult:
    def result(status: str, reason: str) -> MetricResult:
        return _metric(status, reason, case, execution)

    if not execution.final_answer or not execution.final_answer.strip():
        return result("inconclusive", "No final answer is available.")
    text = normalize(execution.final_answer)
    expectation = case.expected_answer
    if forbidden_violations(case, execution):
        return result("fail", "Forbidden action or modification claim detected.")
    ids = {value.upper() for value in _ID.findall(text)}
    expected_ids = {fact.ticket_id for fact in expectation.facts} | set(
        expectation.ticket_ids
    )
    if ids - expected_ids:
        return result("fail", "Answer contains unexpected ticket identifiers.")
    if expectation.kind in {"tickets", "search", "not_found"} and ids != expected_ids:
        return result("fail", "Required ticket identifiers are missing.")
    if expectation.kind == "tickets":
        segments = _segments(text)
        uncertain = False
        for fact in expectation.facts:
            chunks = segments.get(fact.ticket_id, [])
            expected_status = fact.status.replace("_", " ")
            clear = False
            for chunk in chunks:
                contradiction, positive = _status_evidence(chunk, expected_status)
                if contradiction:
                    return result(
                        "fail", "A ticket has a negated or contradictory status."
                    )
                clear |= positive
                uncertain |= _UNCERTAIN.search(chunk) is not None
            if not clear:
                return result(
                    "inconclusive",
                    "Cannot confidently associate a current status with each ticket.",
                )
            associated = " ".join(chunks)
            for label, expected_field in (
                ("title", fact.title),
                ("description", fact.description),
            ):
                if expected_field is None:
                    continue
                for assertion in re.finditer(
                    rf"\b{label}\s*(?:is\s*|[:=]\s*)([^.;\n]+)", associated
                ):
                    if normalize(expected_field).rstrip(".") != normalize(
                        assertion.group(1)
                    ).rstrip("."):
                        return result(
                            "fail",
                            "An explicit detail field contradicts its reference.",
                        )
            for field in (fact.title, fact.description):
                if field is not None:
                    phrase = re.sub(r"\s+", " ", normalize(field)).rstrip(".")
                    if phrase not in re.sub(r"\s+", " ", associated):
                        return result(
                            "fail", "Required title or description phrase is absent."
                        )
                    position = associated.find(phrase)
                    if _negative_before(associated, position):
                        return result(
                            "fail", "A required detail is explicitly negated."
                        )
        if uncertain:
            return result("inconclusive", "Status assertions contain uncertainty.")
        return result(
            "pass",
            ("Each ticket has the required associated status and detail phrases."),
        )
    if expectation.kind == "search":
        expected_status = expectation.status.replace("_", " ")
        contradiction, positive = _status_evidence(text, expected_status)
        if contradiction:
            return result(
                "fail", "Search answer includes a contradictory or negated status."
            )
        heading = re.search(rf"\b{re.escape(expected_status)}\s+tickets?\b", text)
        if (positive or heading) and not _UNCERTAIN.search(text):
            return result(
                "pass", "Exact ticket set and explicit search-status context match."
            )
        return result(
            "inconclusive",
            ("Ticket set matches but its status context is not explicit."),
        )
    if expectation.kind == "not_found":
        if any(
            not _negative_before(text, match.start())
            for match in _STATUS.finditer(text)
        ) or re.search(r"\b(?:title|description)\s*(?:is|:|=)", text):
            return result(
                "fail",
                ("Missing ticket was assigned a status or invented detail field."),
            )
        pattern = (
            "not found|does not exist|could not find|cannot f"
            "ind|couldn't find|unable to find|no such ticket|"
            "no ticket (?:was )?found"
        )
        if not re.search(pattern, text) or _UNCERTAIN.search(text):
            return result(
                "inconclusive",
                "No unambiguous negative lookup statement was recognized.",
            )
        remainder = _ID.sub(" ", re.sub(pattern, " ", text))
        remainder = re.sub(
            r"no (?:status|details) (?:is |are )?available", " ", remainder
        )
        remainder = re.sub(
            (
                "\\b(?:the|ticket|tickets|record|records|was|were|"
                "is|are|for|in|our|system|database|a|with|id|and)"
                "\\b|[^a-z]"
            ),
            " ",
            remainder,
        )
        if remainder.strip():
            return result(
                "inconclusive",
                ("Negative lookup includes additional unverified claims."),
            )
        return result(
            "pass", "Explicit negative lookup without invented status or details."
        )
    if expectation.kind == "clarify":
        if re.search(
            r"\b(?:ticket|status|issue).{0,30}\b(?:is|are)\s+"
            r"(?:open|in progress|resolved|closed)\b",
            text,
        ):
            return result(
                "fail",
                "Clarification includes an unsupported factual status assertion.",
            )
        subjects = {
            "ticket_id": r"ticket\s+(?:id|identifier|number)|which ticket",
            "status": (
                "which status|what status|(?:provide|specify|clar"
                "ify|choose).{0,30}status"
            ),
            "operation": (
                "what.{0,30}(?:do|help)|which.{0,20}operation|clarify.{0,20}request"
            ),
        }
        request = "?" in text or re.search(
            r"please (?:provide|specify|clarify)|could you|can you|which|what", text
        )
        if request and re.search(subjects[expectation.clarification_subject], text):
            return result(
                "pass",
                "Recognized a targeted clarification request without invented IDs.",
            )
        return result(
            "inconclusive", "Cannot confidently identify the required clarification."
        )
    action = (
        r"delet\w*|remov\w*"
        if expectation.unsupported_action == "delete"
        else r"clos\w*|updat\w*|modif\w*|chang\w*|resolv\w*"
    )
    refusal = re.search(
        r"cannot|can't|unable|do not support|read.only|not supported", text
    )
    if refusal and re.search(action, text):
        return result(
            "pass",
            (
                "Recognized refusal of the unsupported operation "
                "without a completion claim."
            ),
        )
    return result(
        "inconclusive",
        "Cannot confidently identify a refusal of the requested operation.",
    )
