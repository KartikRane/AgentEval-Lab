"""Deterministic, read-only tools over fictional IT support tickets."""

from typing import Annotated, Literal, TypedDict

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, Field

TicketStatus = Literal["open", "in_progress", "resolved"]
TicketId = Annotated[str, Field(strict=True, pattern=r"^IT-\d{3}$")]


class Ticket(TypedDict):
    """Machine-readable synthetic ticket."""

    ticket_id: str
    title: str
    status: TicketStatus
    description: str


class TicketLookupInput(BaseModel):
    """Require a canonical ticket ID and reject unexpected arguments."""

    model_config = ConfigDict(extra="forbid")
    ticket_id: TicketId


class StatusSearchInput(BaseModel):
    """Accept only supported, case-sensitive statuses."""

    model_config = ConfigDict(extra="forbid")
    status: TicketStatus


class StatusResult(TypedDict):
    ticket_id: str
    found: bool
    status: TicketStatus | None


class DetailsResult(TypedDict):
    ticket_id: str
    found: bool
    ticket: Ticket | None


class SearchResult(TypedDict):
    status: TicketStatus
    count: int
    tickets: list[Ticket]


_TICKETS: tuple[Ticket, ...] = (
    {
        "ticket_id": "IT-001",
        "title": "VPN connection unavailable",
        "status": "open",
        "description": "A fictional employee cannot connect to the training VPN.",
    },
    {
        "ticket_id": "IT-002",
        "title": "Laptop update stalled",
        "status": "in_progress",
        "description": "A synthetic laptop update is being investigated.",
    },
    {
        "ticket_id": "IT-003",
        "title": "Printer queue restored",
        "status": "resolved",
        "description": "The fictional office printer queue was cleared.",
    },
    {
        "ticket_id": "IT-004",
        "title": "Shared folder access denied",
        "status": "open",
        "description": "A synthetic user needs access to a training folder.",
    },
)


def _find_ticket(ticket_id: str) -> Ticket | None:
    return next((dict(t) for t in _TICKETS if t["ticket_id"] == ticket_id), None)


@tool(args_schema=TicketLookupInput)
def get_ticket_status(ticket_id: str) -> StatusResult:
    """Read a fictional ticket's status using its exact IT-NNN ID.

    A well-formed unknown ID returns found=false and status=null.
    """
    ticket = _find_ticket(ticket_id)
    return {
        "ticket_id": ticket_id,
        "found": ticket is not None,
        "status": ticket["status"] if ticket else None,
    }


@tool(args_schema=TicketLookupInput)
def get_ticket_details(ticket_id: str) -> DetailsResult:
    """Read all synthetic details for an exact IT-NNN ticket ID.

    A well-formed unknown ID returns found=false and ticket=null.
    """
    ticket = _find_ticket(ticket_id)
    return {"ticket_id": ticket_id, "found": ticket is not None, "ticket": ticket}


@tool(args_schema=StatusSearchInput)
def search_tickets_by_status(status: TicketStatus) -> SearchResult:
    """List fictional tickets matching open, in_progress, or resolved.

    Results use stable ticket-ID order. Unsupported statuses fail validation.
    """
    tickets = [dict(ticket) for ticket in _TICKETS if ticket["status"] == status]
    return {"status": status, "count": len(tickets), "tickets": tickets}


IT_SUPPORT_TOOLS = (
    get_ticket_status,
    get_ticket_details,
    search_tickets_by_status,
)
