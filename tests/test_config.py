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
