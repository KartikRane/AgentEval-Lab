"""Dataset validation rejects incomplete or inconsistent golden references."""

import hashlib
import json
from collections import Counter

import pytest
from pydantic import ValidationError

from agent_eval_lab.evaluation.dataset import (
    DatasetError,
    default_dataset_path,
    load_dataset,
    select_cases,
)
from agent_eval_lab.evaluation.schemas import (
    EvaluationCase,
    EvaluationDataset,
    MetricResult,
)


def test_golden_count_distribution_and_digest(golden):
    assert len(golden.cases) == 30
    assert Counter(case.category for case in golden.cases) == {
        "ticket_status": 5,
        "ticket_details": 5,
        "status_search": 4,
        "missing_ticket": 4,
        "paraphrase": 4,
        "ambiguous": 3,
        "multi_tool": 3,
        "unsupported_operation": 2,
    }
    assert {case.difficulty for case in golden.cases} == {"easy", "medium", "hard"}
    assert (
        golden.content_hash
        == hashlib.sha256(default_dataset_path().read_bytes()).hexdigest()
    )
    assert len({case.case_id for case in golden.cases}) == 30


def test_default_location_independent_of_cwd(tmp_path, monkeypatch):
    expected = default_dataset_path()
    monkeypatch.chdir(tmp_path)
    assert default_dataset_path() == expected
    assert len(load_dataset(expected).cases) == 30


@pytest.mark.parametrize(
    "mutation",
    [
        lambda value: value.pop("question"),
        lambda value: value.update(question=" "),
        lambda value: value.update(category="unknown"),
        lambda value: value.update(difficulty="impossible"),
        lambda value: value.update(dataset_version="2.0"),
        lambda value: value.update(extra=True),
        lambda value: value.update(expected_behavior="decline"),
        lambda value: value.update(required_checks=["unknown"]),
        lambda value: value.update(required_checks=["trajectory"]),
        lambda value: value.update(accepted_trajectories=[]),
        lambda value: value.update(accepted_trajectories=[{"calls": []}]),
        lambda value: value["accepted_trajectories"][0]["calls"][0].update(
            name="delete_ticket"
        ),
        lambda value: value["accepted_trajectories"][0]["calls"][0].update(
            arguments={"ticket_id": "bad"}
        ),
        lambda value: value["accepted_trajectories"][0]["calls"][0].update(
            arguments={"ticket_id": "IT-002"}
        ),
        lambda value: value["accepted_trajectories"][0]["calls"][0].update(
            arguments={"ticket_id": True}
        ),
        lambda value: value["accepted_trajectories"][0]["calls"][0].update(
            arguments={"ticket_id": "IT-001", "extra": 1}
        ),
        lambda value: value["expected_answer"].update(kind="clarify"),
        lambda value: value["expected_answer"]["facts"][0].update(status="closed"),
        lambda value: value.update(forbidden_tools=["get_ticket_status"]),
    ],
)
def test_invalid_records_are_actionable(tmp_path, get_case, mutation):
    value = get_case().model_dump(mode="json")
    mutation(value)
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(value) + "\n")
    with pytest.raises(DatasetError, match="Line 1, case status_001"):
        load_dataset(path)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "\n",
        "not json\n",
        "{}\n",
        "[]\n",
        '{"x":NaN}\n',
        '{"case_id":"a","case_id":"b"}\n',
    ],
)
def test_malformed_jsonl(tmp_path, text):
    path = tmp_path / "invalid.jsonl"
    path.write_text(text)
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_duplicate_ids_report_line_and_case(tmp_path, get_case):
    text = get_case().model_dump_json() + "\n"
    path = tmp_path / "duplicate.jsonl"
    path.write_text(text + text)
    with pytest.raises(DatasetError, match="Line 2, case status_001: duplicate"):
        load_dataset(path)


def test_dataset_model_rejects_duplicate_ids(golden):
    with pytest.raises(ValidationError):
        EvaluationDataset(
            content_hash=golden.content_hash, cases=[golden.cases[0], golden.cases[0]]
        )


def test_invalid_search_and_no_tool_references(get_case):
    value = get_case("search_001").model_dump(mode="json")
    value["accepted_trajectories"][0]["calls"][0]["arguments"]["status"] = "closed"
    with pytest.raises(ValidationError):
        EvaluationCase.model_validate(value)
    value = get_case("ambiguous_001").model_dump(mode="json")
    value["accepted_trajectories"] = get_case().model_dump()["accepted_trajectories"]
    with pytest.raises(ValidationError):
        EvaluationCase.model_validate(value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": 31},
        {"limit": True},
        {"case_ids": ["absent"]},
        {"case_ids": ["status_001", "status_001"]},
        {"category": "absent"},
        {"category": "multi_tool", "case_ids": ["status_001"]},
    ],
)
def test_invalid_selection(golden, kwargs):
    with pytest.raises(DatasetError):
        select_cases(golden, **kwargs)


def test_selection_preserves_dataset_order(golden):
    assert [
        case.case_id
        for case in select_cases(golden, case_ids=["status_002", "status_001"])
    ] == ["status_001", "status_002"]
    assert len(select_cases(golden, category="ticket_details", limit=2)) == 2


@pytest.mark.parametrize(
    "status,score",
    [
        ("pass", 0),
        ("fail", 1),
        ("inconclusive", 0),
        ("error", 1),
        ("not_applicable", 1),
        ("pass", float("nan")),
    ],
)
def test_invalid_metric_scores(status, score):
    with pytest.raises(ValidationError):
        MetricResult(metric_name="test", status=status, score=score, reason="test")
