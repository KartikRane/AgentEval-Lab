"""Groq construction is validated without making a provider request."""

from unittest.mock import patch

import pytest
from langchain_groq import ChatGroq
from pydantic import SecretStr

from agent_eval_lab.config import Settings
from agent_eval_lab.models import ModelConfigurationError, create_model


def test_model_settings_propagation():
    settings = Settings(
        groq_api_key=SecretStr("offline-credential-marker"),
        model_provider="groq",
        model_id="configured-model",
        temperature=0.2,
        request_timeout=12,
        max_output_tokens=128,
    )
    with patch("agent_eval_lab.models.ChatGroq") as constructor:
        model = create_model(settings)
    assert model is constructor.return_value
    constructor.assert_called_once_with(
        model="configured-model",
        api_key=settings.groq_api_key,
        temperature=0.2,
        timeout=12,
        max_tokens=128,
        max_retries=0,
        cache=False,
        model_kwargs={"parallel_tool_calls": False, "include_reasoning": False},
    )


def test_real_constructor_does_not_make_requests():
    model = create_model(Settings(groq_api_key=SecretStr("offline-credential-marker")))
    assert isinstance(model, ChatGroq)
    assert model.model_name == "openai/gpt-oss-20b"
    assert model.max_retries == 0


@pytest.mark.parametrize("key", [None, SecretStr(""), SecretStr("   ")])
def test_missing_credentials(key):
    with pytest.raises(ModelConfigurationError) as error:
        create_model(Settings(groq_api_key=key))
    assert error.value.category == "missing_credentials"


def test_unsupported_provider():
    with pytest.raises(ModelConfigurationError) as error:
        create_model(Settings(model_provider="unsupported"))
    assert error.value.category == "unsupported_provider"
