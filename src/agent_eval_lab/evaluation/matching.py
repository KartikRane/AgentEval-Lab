"""One shared, deterministic reference choice for all tool-related checks."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

from agent_eval_lab.evaluation.schemas import EvaluationCase, ExpectedTrajectory
from agent_eval_lab.schemas import ToolCallRecord


def strict_equal(left: Any, right: Any) -> bool:
    """Object key order is irrelevant; scalar types, casing and whitespace are not."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            strict_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            strict_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return left == right


@dataclass(frozen=True)
class TrajectoryMatch:
    index: int
    reference: ExpectedTrajectory
    calls: list[ToolCallRecord]
    mapping: dict[int, int]
    selection_ok: bool
    arguments_ok: bool
    trajectory_ok: bool
    ambiguous: bool = False


def _candidate(
    index: int, reference: ExpectedTrajectory, calls: list[ToolCallRecord]
) -> tuple[tuple[int, int, int, int], TrajectoryMatch]:
    remaining = set(range(len(calls)))
    mapping = {}
    exact = 0
    # Match exact name/arguments first, then same-name mismatches for diagnostics.
    for expected_index, expected in enumerate(reference.calls):
        actual_index = next(
            (
                i
                for i in sorted(remaining)
                if calls[i].name == expected.name
                and strict_equal(calls[i].arguments, expected.arguments)
            ),
            None,
        )
        if actual_index is not None:
            mapping[expected_index] = actual_index
            remaining.remove(actual_index)
            exact += 1
    for expected_index, expected in enumerate(reference.calls):
        if expected_index not in mapping:
            actual_index = next(
                (i for i in sorted(remaining) if calls[i].name == expected.name), None
            )
            if actual_index is not None:
                mapping[expected_index] = actual_index
                remaining.remove(actual_index)
    selection_ok = Counter(call.name for call in calls) == Counter(
        call.name for call in reference.calls
    )
    arguments_ok = selection_ok and exact == len(reference.calls)
    trajectory_ok = arguments_ok and (
        not reference.ordered
        or all(
            actual.name == expected.name
            and strict_equal(actual.arguments, expected.arguments)
            for actual, expected in zip(calls, reference.calls, strict=True)
        )
    )
    quality = (
        int(trajectory_ok),
        exact,
        len(mapping),
        -abs(len(calls) - len(reference.calls)),
    )
    return quality, TrajectoryMatch(
        index, reference, calls, mapping, selection_ok, arguments_ok, trajectory_ok
    )


def match_trajectory(
    case: EvaluationCase, calls: list[ToolCallRecord]
) -> TrajectoryMatch:
    ordered = sorted(calls, key=lambda call: call.order)
    candidates = [
        _candidate(i, reference, ordered)
        for i, reference in enumerate(case.accepted_trajectories)
    ]
    best_quality = max(quality for quality, _ in candidates)
    winners = [match for quality, match in candidates if quality == best_quality]
    best = winners[0]
    return TrajectoryMatch(
        best.index,
        best.reference,
        best.calls,
        best.mapping,
        best.selection_ok,
        best.arguments_ok,
        best.trajectory_ok,
        ambiguous=len(winners) > 1,
    )
