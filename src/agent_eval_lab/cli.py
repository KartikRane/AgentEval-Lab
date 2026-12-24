"""Offline ticket commands and explicitly enabled live agent execution."""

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
    """Run local tools or opt into the bounded live agent CLI."""
    parser = argparse.ArgumentParser(
        description="AgentEval Lab: offline tickets and explicitly enabled live agents."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Run a deterministic demonstration of all tools")
    status = commands.add_parser("status", help="Read a ticket's status")
    status.add_argument("ticket_id", help="Canonical ID such as IT-001")
    details = commands.add_parser("details", help="Read a ticket's details")
    details.add_argument("ticket_id", help="Canonical ID such as IT-001")
    search = commands.add_parser("search", help="List tickets by status")
    search.add_argument("status", choices=["open", "in_progress", "resolved"])
    agent = commands.add_parser(
        "agent", help="Execute a bounded Groq agent (requires --live)"
    )
    agent.add_argument("question", help="Natural-language IT support question")
    agent.add_argument(
        "--live", action="store_true", help="Authorize external Groq requests"
    )
    agent.add_argument(
        "--json", action="store_true", help="Print the structured execution result"
    )
    agent.add_argument(
        "--trace", action="store_true", help="Opt into external LangSmith tracing"
    )
    from agent_eval_lab.evaluation.cli import add_commands, handle_command

    add_commands(commands)
    args = parser.parse_args(argv)
    if args.command in {"dataset", "evaluate"}:
        return handle_command(args, parser)
    if args.command == "agent":
        if not args.live:
            parser.error(
                "The agent command requires explicit --live before any model request."
            )
        from agent_eval_lab.config import load_settings
        from agent_eval_lab.runner import run_agent

        try:
            settings = load_settings()
        except (ValidationError, OSError):
            parser.exit(
                2,
                "Invalid or unreadable configuration; check local settings.\n",
            )
        execution = run_agent(args.question, settings, live=True, trace=args.trace)
        if args.json:
            print(execution.model_dump_json(indent=2))
        else:
            print(f"Run: {execution.run_id} | Status: {execution.status}")
            print(
                f"Provider: {execution.provider} | Model: {execution.requested_model}"
            )
            print(
                execution.final_answer
                or f"Error [{execution.error_category}]: {execution.error_detail}"
            )
            for call in execution.tool_calls:
                print(f"Tool {call.order}: {call.name} [{call.call_id}] {call.status}")
                print(json.dumps({"arguments": call.arguments, "result": call.result}))
            print(
                f"Model calls: {execution.model_call_count} | "
                f"Tools executed/requested: {execution.tool_call_count}/"
                f"{execution.requested_tool_call_count} | "
                f"Latency: {execution.latency_seconds:.3f}s"
            )
            print(
                f"Tokens in/out/total: {execution.input_tokens}/"
                f"{execution.output_tokens}/{execution.total_tokens}"
            )
            for warning in execution.warnings:
                print(f"Warning: {warning}")
        return 0 if execution.status == "success" else 1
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
