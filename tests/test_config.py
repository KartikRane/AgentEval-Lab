"""Configuration stays optional and does not modify the process environment."""

import os

import pytest
from pydantic import ValidationError

from agent_eval_lab.config import Settings, load_settings


def test_defaults():
    assert load_settings(None, environ={}) == Settings(
        model_provider=None, model_id=None
    )


def test_environment_overrides_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "AGENT_EVAL_MODEL_PROVIDER=file-provider\nAGENT_EVAL_MODEL_ID=file-model\n"
    )
    before = dict(os.environ)
    settings = load_settings(path, environ={"AGENT_EVAL_MODEL_ID": "env-model"})
    assert settings.model_provider == "file-provider"
    assert settings.model_id == "env-model"
    assert dict(os.environ) == before


def test_real_environment(monkeypatch):
    monkeypatch.setenv("AGENT_EVAL_MODEL_PROVIDER", "test-provider")
    monkeypatch.setenv("AGENT_EVAL_MODEL_ID", "test-model")
    assert load_settings(None).model_id == "test-model"
    assert load_settings(None).model_provider == "test-provider"


def test_missing_file_is_optional(tmp_path):
    assert load_settings(tmp_path / "absent", environ={}) == Settings()


@pytest.mark.parametrize("key", ["AGENT_EVAL_MODEL_PROVIDER", "AGENT_EVAL_MODEL_ID"])
@pytest.mark.parametrize("value", ["", "   "])
def test_blank_values_rejected(key, value):
    with pytest.raises(ValidationError):
        load_settings(None, environ={key: value})


def test_does_not_search_parent_directories(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("AGENT_EVAL_MODEL_ID=parent-model\n")
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert load_settings(environ={}) == Settings()


def test_phase_1b_defaults_and_secret_exclusion():
    from pydantic import SecretStr

    marker = "offline-config-marker"
    settings = Settings(
        groq_api_key=SecretStr(marker), langsmith_api_key=SecretStr(marker)
    )
    assert settings.langsmith_tracing is False
    assert settings.max_model_calls == settings.max_tool_calls == 4
    assert settings.request_timeout == 30
    assert settings.max_output_tokens == 1024
    assert settings.max_retries == 0
    assert marker not in repr(settings)
    assert marker not in settings.model_dump_json()
    assert "groq_api_key" not in settings.model_dump()


def test_phase_1b_environment_overrides():
    settings = load_settings(
        None,
        environ={
            "AGENT_EVAL_MAX_MODEL_CALLS": "2",
            "AGENT_EVAL_MAX_TOOL_CALLS": "3",
            "AGENT_EVAL_REQUEST_TIMEOUT": "7.5",
            "AGENT_EVAL_EXECUTION_TIMEOUT": "20",
            "AGENT_EVAL_MAX_OUTPUT_TOKENS": "128",
            "AGENT_EVAL_TEMPERATURE": "0.3",
            "GROQ_API_KEY": "offline-env-marker",
            "LANGSMITH_TRACING": "false",
            "LANGSMITH_PROJECT": "offline-project",
        },
    )
    assert settings.max_model_calls == 2
    assert settings.max_tool_calls == 3
    assert settings.request_timeout == 7.5
    assert settings.execution_timeout == 20
    assert settings.max_output_tokens == 128
    assert settings.temperature == 0.3
    assert settings.groq_api_key.get_secret_value() == "offline-env-marker"
    assert settings.langsmith_project == "offline-project"


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_model_calls", 0),
        ("max_tool_calls", -1),
        ("request_timeout", 0),
        ("execution_timeout", -1),
        ("max_output_tokens", 0),
        ("max_retries", 1),
        ("temperature", -1),
        ("request_timeout", float("inf")),
    ],
)
def test_invalid_execution_settings(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})
