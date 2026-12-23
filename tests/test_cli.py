"""Verify offline CLI output and user-facing errors."""

import json

import pytest

from agent_eval_lab.cli import main


def test_demo(capsys):
    assert main(["demo"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"]["status"] == "open"
    assert result["details"]["ticket"]["ticket_id"] == "IT-002"
    assert result["search"]["count"] == 2


@pytest.mark.parametrize(
    "args,key,value",
    [
        (["status", "IT-001"], "status", "open"),
        (["details", "IT-999"], "found", False),
        (["search", "resolved"], "count", 1),
    ],
)
def test_commands(args, key, value, capsys):
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)[key] == value


@pytest.mark.parametrize("args", [["status", "bad"], ["search", "closed"], []])
def test_invalid_command(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "demo" in capsys.readouterr().out


def test_agent_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["agent", "--help"])
    assert exc.value.code == 0
    assert "--live" in capsys.readouterr().out


def test_agent_guard_does_not_load_configuration(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("The live guard must precede settings loading")

    monkeypatch.setattr("agent_eval_lab.config.load_settings", forbidden)
    with pytest.raises(SystemExit) as exc:
        main(["agent", "Status of IT-001?"])
    assert exc.value.code == 2
    assert "--live" in capsys.readouterr().err


@pytest.mark.parametrize("json_output", [False, True])
def test_agent_missing_credentials(monkeypatch, capsys, json_output):
    from agent_eval_lab.config import Settings

    monkeypatch.setattr("agent_eval_lab.config.load_settings", lambda: Settings())
    args = ["agent", "--live", "Status?"] + (["--json"] if json_output else [])
    assert main(args) == 1
    output = capsys.readouterr().out
    if json_output:
        assert json.loads(output)["error_category"] == "missing_credentials"
    else:
        assert "missing_credentials" in output


@pytest.mark.parametrize("json_output", [False, True])
def test_agent_output(monkeypatch, capsys, json_output):
    from agent_eval_lab.config import Settings
    from agent_eval_lab.schemas import ExecutionResult

    monkeypatch.setattr("agent_eval_lab.config.load_settings", lambda: Settings())

    def completed(question, settings, **kwargs):
        assert kwargs == {"live": True, "trace": False}
        return ExecutionResult(
            question=question,
            provider="groq",
            requested_model="test",
            status="success",
            final_answer="open",
        )

    monkeypatch.setattr("agent_eval_lab.runner.run_agent", completed)
    args = ["agent", "--live", "Status?"] + (["--json"] if json_output else [])
    assert main(args) == 0
    output = capsys.readouterr().out
    if json_output:
        assert json.loads(output)["final_answer"] == "open"
    else:
        assert "open" in output and "Model calls:" in output


def test_invalid_configuration_does_not_print_values(monkeypatch, capsys):
    from agent_eval_lab.config import Settings

    def invalid():
        return Settings(max_model_calls="private-invalid-value")

    monkeypatch.setattr("agent_eval_lab.config.load_settings", invalid)
    with pytest.raises(SystemExit) as exc:
        main(["agent", "--live", "Status?"])
    assert exc.value.code == 2
    assert "private-invalid-value" not in capsys.readouterr().err
