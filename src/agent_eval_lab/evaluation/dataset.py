"""Strict JSONL loading and deterministic case selection."""

import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from agent_eval_lab.evaluation.schemas import (
    CATEGORIES,
    EvaluationCase,
    EvaluationDataset,
)


class DatasetError(ValueError):
    """An actionable dataset diagnostic without a raw input dump."""


def default_dataset_path() -> Path:
    """Locate the dataset relative to the source checkout, never the caller's cwd.

    Wheels do not bundle the dataset; installed copies must use an explicit path.
    """
    root = Path(__file__).resolve().parents[3]
    path = root / "datasets" / "ticket_agent_v1.jsonl"
    if not (root / "pyproject.toml").is_file() or not path.is_file():
        raise DatasetError(
            "Default dataset requires a source checkout; supply --dataset PATH."
        )
    return path


def _constant(value: str):
    raise ValueError("non-finite JSON number")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def load_dataset(path: str | Path) -> EvaluationDataset:
    "Validate every line before returning any cases; never skip malformed records."
    try:
        raw = Path(path).read_bytes()
        lines = raw.decode("utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise DatasetError("Dataset could not be read as UTF-8 JSONL.") from exc
    cases = []
    seen = set()
    for number, line in enumerate(lines, 1):
        identifier = "unknown"
        try:
            value = json.loads(
                line, parse_constant=_constant, object_pairs_hook=_object
            )
            if isinstance(value, dict):
                candidate = value.get("case_id")
                if (
                    isinstance(candidate, str)
                    and candidate.isascii()
                    and candidate.replace("_", "").isalnum()
                ):
                    identifier = candidate[:64]
            case = EvaluationCase.model_validate(value)
            if case.case_id in seen:
                raise ValueError("duplicate case identifier")
            seen.add(case.case_id)
            cases.append(case)
        except (ValueError, ValidationError) as exc:
            if isinstance(exc, ValidationError):
                first = exc.errors(include_input=False, include_url=False)[0]
                detail = (
                    f"{'.'.join(map(str, first['loc'])) or 'record'}: {first['msg']}"
                )
            elif isinstance(exc, json.JSONDecodeError):
                detail = "malformed JSON"
            else:
                detail = str(exc)
            raise DatasetError(f"Line {number}, case {identifier}: {detail}") from None
    if not cases:
        raise DatasetError("Dataset must contain at least one JSONL case.")
    return EvaluationDataset(content_hash=hashlib.sha256(raw).hexdigest(), cases=cases)


def select_cases(
    dataset: EvaluationDataset,
    *,
    case_ids: list[str] | None = None,
    category: str | None = None,
    limit: int | None = None,
) -> list[EvaluationCase]:
    if limit is not None and (
        type(limit) is not int or limit < 1 or limit > len(dataset.cases)
    ):
        raise DatasetError("Limit must be between 1 and the dataset case count.")
    if category is not None and category not in CATEGORIES:
        raise DatasetError("Unknown category.")
    known = {case.case_id for case in dataset.cases}
    if case_ids is not None and (
        not case_ids
        or len(set(case_ids)) != len(case_ids)
        or not set(case_ids) <= known
    ):
        raise DatasetError("Case IDs must be known, unique identifiers.")
    selected = [
        case
        for case in dataset.cases
        if (
            (case_ids is None or case.case_id in case_ids)
            and (category is None or case.category == category)
        )
    ]
    if not selected:
        raise DatasetError("Selection contains no cases.")
    return selected[:limit] if limit is not None else selected
