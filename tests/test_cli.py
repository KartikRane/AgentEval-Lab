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
