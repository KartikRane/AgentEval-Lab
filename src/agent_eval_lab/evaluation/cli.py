"""Dataset inspection and guarded evaluation presentation with argparse."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from agent_eval_lab.config import Settings, load_settings
from agent_eval_lab.evaluation.dataset import (
    DatasetError,
    default_dataset_path,
    load_dataset,
    select_cases,
)
from agent_eval_lab.evaluation.reporting import (
    exit_code,
    readable_summary,
    to_json,
    write_result,
)
from agent_eval_lab.evaluation.runner import run_evaluation
from agent_eval_lab.evaluation.schemas import CATEGORIES, ExecutionConfiguration


def add_commands(commands) -> None:
    dataset = commands.add_parser(
        "dataset", help="Validate and inspect reference datasets offline"
    )
    actions = dataset.add_subparsers(dest="dataset_command", required=True)
    for name in ("validate", "summary", "show"):
        command = actions.add_parser(
            name, help=f"{name.title()} reference data without executing an agent"
        )
        command.add_argument(
            "--dataset", type=Path, help=("Explicit JSONL dataset path")
        )
        if name == "show":
            command.add_argument("case_id")
        else:
            command.add_argument(
                "--json", action="store_true", help="Machine-readable output"
            )
    evaluate = commands.add_parser(
        "evaluate", help="Plan or explicitly run bounded evaluation"
    )
    mode = evaluate.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and show the plan without executing cases",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Authorize external requests for selected cases",
    )
    evaluate.add_argument("--dataset", type=Path)
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--case-id", action="append", dest="case_ids")
    evaluate.add_argument("--category", choices=CATEGORIES)
    evaluate.add_argument(
        "--all",
        action="store_true",
        help="Explicitly authorize all dataset cases with --live",
    )
    evaluate.add_argument("--json", action="store_true")
    evaluate.add_argument(
        "--output", type=Path, help="Write JSON to a new file without overwriting"
    )


def configuration(settings: Settings) -> ExecutionConfiguration:
    """Explicit allowlist; never serialize a settings/environment dump."""
    return ExecutionConfiguration(
        provider=settings.model_provider or "groq",
        requested_model=settings.model_id or "openai/gpt-oss-20b",
        **{
            field: getattr(settings, field)
            for field in (
                "max_model_calls",
                "max_tool_calls",
                "request_timeout",
                "execution_timeout",
                "max_output_tokens",
                "temperature",
                "max_retries",
            )
        },
    )


def handle_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    try:
        dataset = load_dataset(
            args.dataset if args.dataset is not None else default_dataset_path()
        )
        if args.command == "dataset":
            if args.dataset_command == "show":
                case = select_cases(dataset, case_ids=[args.case_id])[0]
                print(case.model_dump_json(indent=2))
            else:
                value = {
                    "valid": True,
                    "dataset_name": dataset.name,
                    "dataset_version": dataset.version,
                    "content_hash": dataset.content_hash,
                    "case_count": len(dataset.cases),
                    "categories": dict(
                        sorted(Counter(case.category for case in dataset.cases).items())
                    ),
                    "difficulties": dict(
                        sorted(
                            Counter(case.difficulty for case in dataset.cases).items()
                        )
                    ),
                }
                if args.json or args.dataset_command == "summary":
                    print(json.dumps(value, sort_keys=True, indent=2))
                else:
                    print(
                        f"Dataset valid: {len(dataset.cases)} cases, "
                        f"version {dataset.version}, SHA-256 {dataset.content_hash}"
                    )
            return 0
        if args.all and (
            not args.live or args.limit is not None or args.case_ids or args.category
        ):
            raise DatasetError(
                "--all requires --live and cannot be combined with selection filters."
            )
        if args.dry_run and args.output is not None:
            raise DatasetError(
                "--output is only available for executed evaluation results."
            )
        cases = select_cases(
            dataset, case_ids=args.case_ids, category=args.category, limit=args.limit
        )
        if args.live and not args.all:
            if args.limit is None and not args.case_ids:
                raise DatasetError(
                    "Live evaluation requires --limit or --case-id; f"
                    "ull execution requires --all."
                )
            if len(cases) == len(dataset.cases):
                raise DatasetError(
                    "Full dataset execution requires the separate --all --live opt-in."
                )
        if args.output is not None and args.output.exists():
            raise DatasetError("Output file already exists; choose a new path.")
        # Dry-run does not read .env; only defaults and explicit process variables.
        settings = load_settings(None) if args.dry_run else load_settings()
        config = configuration(settings)
        if args.dry_run:
            plan = {
                "mode": "dry_run",
                "dataset_name": dataset.name,
                "dataset_version": dataset.version,
                "dataset_content_hash": dataset.content_hash,
                "selected_case_ids": [case.case_id for case in cases],
                "category_distribution": dict(
                    sorted(Counter(case.category for case in cases).items())
                ),
                "cases_to_execute": len(cases),
                "configuration": config.model_dump(mode="json"),
                "configuration_source": "defaults_and_environment_without_dotenv",
            }
            print(json.dumps(plan, sort_keys=True, indent=2))
            return 0
        from agent_eval_lab.runner import run_agent

        result = run_evaluation(
            dataset,
            lambda question: run_agent(question, settings, live=True, trace=False),
            cases=cases,
            configuration=config,
        )
        if args.output is not None:
            write_result(result, args.output)
        print(
            to_json(result) if args.json else readable_summary(result),
            end="" if args.json else "\n",
        )
        return exit_code(result)
    except DatasetError as exc:
        parser.error(str(exc))
    except (ValidationError, OSError):
        parser.exit(
            2,
            "Evaluation configuration or result file could not be processed safely.\n",
        )
    return 2
