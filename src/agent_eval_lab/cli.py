"""Offline command-line access to the simulated ticket tools."""

import argparse
import json
from collections.abc import Sequence

from pydantic import ValidationError

from agent_eval_lab.tools import (
    get_ticket_details,
    get_ticket_status,
    search_tickets_by_status,
)


def main(argv: Sequence[str] | None = None) -> int:
    """Run local tools and print JSON; no LLM or API key is involved."""
    parser = argparse.ArgumentParser(
        description="AgentEval Lab: inspect synthetic IT tickets offline."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run a deterministic demonstration of all tools")
    status = commands.add_parser("status", help="Read a ticket's status")
    status.add_argument("ticket_id", help="Canonical ID such as IT-001")
    details = commands.add_parser("details", help="Read a ticket's details")
    details.add_argument("ticket_id", help="Canonical ID such as IT-001")
    search = commands.add_parser("search", help="List tickets by status")
    search.add_argument("status", choices=["open", "in_progress", "resolved"])
    args = parser.parse_args(argv)
    try:
        match args.command:
            case "demo":
                result = {
                    "status": get_ticket_status.invoke({"ticket_id": "IT-001"}),
                    "details": get_ticket_details.invoke({"ticket_id": "IT-002"}),
                    "search": search_tickets_by_status.invoke({"status": "open"}),
                }
            case "status":
                result = get_ticket_status.invoke({"ticket_id": args.ticket_id})
            case "details":
                result = get_ticket_details.invoke({"ticket_id": args.ticket_id})
            case "search":
                result = search_tickets_by_status.invoke({"status": args.status})
    except ValidationError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0
