"""CLI planning and safety behavior; all executed agent calls are mocked."""

import json
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from agent_eval_lab.cli import main
from agent_eval_lab.config import Settings
from agent_eval_lab.evaluation.runner import run_evaluation


@pytest.mark.parametrize("args", [["dataset", "--help"], ["evaluate", "--help"]])
def test_help(args, capsys):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 0


@pytest.mark.parametrize(
    "args",
    [
        ["dataset", "validate"],
        ["dataset", "summary"],
        ["dataset", "show", "status_001"],
    ],
)
def test_dataset_commands(args, capsys):
    with patch(
        "agent_eval_lab.evaluation.cli.load_settings",
        side_effect=AssertionError("No settings for dataset inspection"),
    ):
        assert main(args) == 0
    output = capsys.readouterr().out
    assert "30" in output or "status_001" in output


def test_dry_run_has_plan_not_artificial_results(capsys):
    with (
        patch(
            "agent_eval_lab.evaluation.cli.load_settings", return_value=Settings()
        ) as settings,
        patch("agent_eval_lab.evaluation.cli.run_evaluation") as execute,
    ):
        assert main(["evaluate", "--dry-run", "--limit", "3"]) == 0
    settings.assert_called_once_with(None)
    execute.assert_not_called()
    plan = json.loads(capsys.readouterr().out)
    assert plan["selected_case_ids"] == ["status_001", "status_002", "status_003"]
    assert plan["cases_to_execute"] == 3
    assert "summary" not in plan and "latency_seconds" not in plan


def test_dry_run_filters_and_redacts_settings(capsys):
    settings = Settings(
        groq_api_key=SecretStr("offline-key-marker"),
        langsmith_api_key=SecretStr("offline-trace-marker"),
    )
    with patch("agent_eval_lab.evaluation.cli.load_settings", return_value=settings):
        assert (
            main(
                [
                    "evaluate",
                    "--dry-run",
                    "--category",
                    "ticket_details",
                    "--limit",
                    "2",
                ]
            )
            == 0
        )
    output = capsys.readouterr().out
    plan = json.loads(output)
    assert plan["category_distribution"] == {"ticket_details": 2}
    assert "offline-key-marker" not in output and "offline-trace-marker" not in output
    assert plan["configuration"]["tracing"] is False


@pytest.mark.parametrize(
    "args",
    [
        ["evaluate"],
        ["evaluate", "--live"],
        ["evaluate", "--live", "--category", "ticket_status"],
        ["evaluate", "--dry-run", "--live"],
        ["evaluate", "--dry-run", "--limit", "0"],
        ["evaluate", "--live", "--limit", "30"],
        ["evaluate", "--live", "--limit", "31"],
        ["evaluate", "--live", "--case-id", "absent"],
        ["evaluate", "--dry-run", "--category", "absent"],
        ["evaluate", "--dry-run", "--output", "results/run.json"],
        ["evaluate", "--dry-run", "--all"],
        ["evaluate", "--live", "--all", "--limit", "3"],
    ],
)
def test_invalid_or_unbounded_options_rejected_before_credentials(args, capsys):
    with patch(
        "agent_eval_lab.evaluation.cli.load_settings",
        side_effect=AssertionError("Guard must precede settings"),
    ):
        with pytest.raises(SystemExit) as error:
            main(args)
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_entire_dataset_validated_before_execution(tmp_path, golden, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text(golden.cases[0].model_dump_json() + "\ninvalid\n")
    with patch("agent_eval_lab.evaluation.cli.run_evaluation") as execute:
        with pytest.raises(SystemExit):
            main(["evaluate", "--live", "--limit", "1", "--dataset", str(path)])
    execute.assert_not_called()
    assert "Line 2" in capsys.readouterr().err


def test_live_adapter_receives_question_only_and_disables_tracing(
    make_execution, capsys
):
    with (
        patch("agent_eval_lab.evaluation.cli.load_settings", return_value=Settings()),
        patch(
            "agent_eval_lab.runner.run_agent", return_value=make_execution()
        ) as execute,
    ):
        assert main(["evaluate", "--live", "--case-id", "status_001", "--json"]) == 0
    execute.assert_called_once()
    args, kwargs = execute.call_args
    assert len(args) == 2 and args[0] == "What is the status of ticket IT-001?"
    assert kwargs == {"live": True, "trace": False}
    assert json.loads(capsys.readouterr().out)["summary"]["passed_tasks"] == 1


def test_json_stdout_and_outputfile(tmp_path, golden, make_execution, capsys):
    result = run_evaluation(
        golden, lambda question: make_execution(), cases=golden.cases[:1]
    )
    path = tmp_path / "results" / "run.json"
    with (
        patch("agent_eval_lab.evaluation.cli.load_settings", return_value=Settings()),
        patch("agent_eval_lab.evaluation.cli.run_evaluation", return_value=result),
    ):
        assert (
            main(
                ["evaluate", "--live", "--limit", "1", "--json", "--output", str(path)]
            )
            == 0
        )
    assert json.loads(capsys.readouterr().out) == json.loads(path.read_text())


def test_existing_output_rejected_before_any_live_call(tmp_path, capsys):
    path = tmp_path / "existing.json"
    path.write_text("existing")
    with patch("agent_eval_lab.evaluation.cli.run_evaluation") as execute:
        with pytest.raises(SystemExit) as error:
            main(["evaluate", "--live", "--limit", "1", "--output", str(path)])
    assert error.value.code == 2 and path.read_text() == "existing"
    execute.assert_not_called()


def test_unknown_case_inspection(capsys):
    with pytest.raises(SystemExit) as error:
        main(["dataset", "show", "absent"])
    assert error.value.code == 2
