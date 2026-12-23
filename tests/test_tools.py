"""Exercise tools through LangChain's public invocation interface."""

import pytest
from pydantic import ValidationError

from agent_eval_lab.tools import (
    get_ticket_details,
    get_ticket_status,
    search_tickets_by_status,
)


def test_existing_status():
    assert get_ticket_status.invoke({"ticket_id": "IT-001"}) == {
        "ticket_id": "IT-001",
        "found": True,
        "status": "open",
    }


@pytest.mark.parametrize(
    "tool,field", [(get_ticket_status, "status"), (get_ticket_details, "ticket")]
)
def test_missing_ticket(tool, field):
    assert tool.invoke({"ticket_id": "IT-999"}) == {
        "ticket_id": "IT-999",
        "found": False,
        field: None,
    }


def test_ticket_details():
    result = get_ticket_details.invoke({"ticket_id": "IT-002"})
    assert result["found"] is True
    assert result["ticket"] == {
        "ticket_id": "IT-002",
        "title": "Laptop update stalled",
        "status": "in_progress",
        "description": "A synthetic laptop update is being investigated.",
    }


@pytest.mark.parametrize(
    "status,ids",
    [
        ("open", ["IT-001", "IT-004"]),
        ("in_progress", ["IT-002"]),
        ("resolved", ["IT-003"]),
    ],
)
def test_filter_status(status, ids):
    result = search_tickets_by_status.invoke({"status": status})
    assert result["status"] == status
    assert result["count"] == len(ids)
    assert [t["ticket_id"] for t in result["tickets"]] == ids
    assert all(t["status"] == status for t in result["tickets"])


@pytest.mark.parametrize("tool", [get_ticket_status, get_ticket_details])
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"ticket_id": ""},
        {"ticket_id": "it-001"},
        {"ticket_id": "IT-1"},
        {"ticket_id": 1},
        {"ticket_id": None},
        {"ticket_id": "IT-001", "unexpected": True},
    ],
)
def test_invalid_lookup(tool, payload):
    with pytest.raises(ValidationError):
        tool.invoke(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"status": "closed"},
        {"status": "OPEN"},
        {"status": ""},
        {"status": None},
        {"status": 1},
        {"status": "open", "extra": True},
    ],
)
def test_invalid_search(payload):
    with pytest.raises(ValidationError):
        search_tickets_by_status.invoke(payload)


@pytest.mark.parametrize(
    "tool,payload",
    [
        (get_ticket_status, {"ticket_id": "IT-001"}),
        (get_ticket_details, {"ticket_id": "IT-001"}),
        (search_tickets_by_status, {"status": "open"}),
    ],
)
def test_determinism_and_result_isolation(tool, payload):
    first = tool.invoke(payload)
    expected = tool.invoke(payload)
    assert first == expected
    if "ticket" in first:
        first["ticket"]["title"] = "Changed by caller"
    elif "tickets" in first:
        first["tickets"][0]["title"] = "Changed by caller"
        first["tickets"].clear()
    else:
        first["status"] = "resolved"
    assert tool.invoke(payload) == expected
