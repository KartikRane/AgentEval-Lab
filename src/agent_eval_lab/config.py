"""Explicit configuration loading; secrets are excluded from representations."""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Settings(BaseModel):
    """Optional provider settings and conservative per-run controls."""

    model_config = ConfigDict(
        frozen=True, str_strip_whitespace=True, hide_input_in_errors=True
    )

    model_provider: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)
    groq_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    langsmith_api_key: SecretStr | None = Field(default=None, exclude=True, repr=False)
    langsmith_tracing: bool = False
    langsmith_project: str = Field(default="agent-eval-lab", min_length=1)
    max_model_calls: int = Field(default=4, ge=1, le=100)
    max_tool_calls: int = Field(default=4, ge=1, le=100)
    request_timeout: float = Field(default=30, gt=0, le=300)
    execution_timeout: float = Field(default=60, gt=0, le=600)
    max_output_tokens: int = Field(default=1024, ge=1, le=8192)
    temperature: float = Field(default=0, ge=0, le=2)
    # SDK retries would conceal HTTP attempts from per-model-call accounting.
    max_retries: int = Field(default=0, ge=0, le=0)


def load_settings(
    env_file: str | Path | None = ".env",
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load defaults < exact local file < environment without modifying os.environ.

    Pass env_file=None to skip files. Parent directories are never searched.
    Credentials are loaded only when the caller explicitly requests settings.
    """
    values: dict[str, str | None] = {}
    if env_file is not None:
        path = Path(env_file)
        if path.exists():
            values.update(dotenv_values(path, interpolate=False))
    values.update(os.environ if environ is None else environ)
    fields = {
        "model_provider": "AGENT_EVAL_MODEL_PROVIDER",
        "model_id": "AGENT_EVAL_MODEL_ID",
        "groq_api_key": "GROQ_API_KEY",
        "langsmith_api_key": "LANGSMITH_API_KEY",
        "langsmith_tracing": "LANGSMITH_TRACING",
        "langsmith_project": "LANGSMITH_PROJECT",
        "max_model_calls": "AGENT_EVAL_MAX_MODEL_CALLS",
        "max_tool_calls": "AGENT_EVAL_MAX_TOOL_CALLS",
        "request_timeout": "AGENT_EVAL_REQUEST_TIMEOUT",
        "execution_timeout": "AGENT_EVAL_EXECUTION_TIMEOUT",
        "max_output_tokens": "AGENT_EVAL_MAX_OUTPUT_TOKENS",
        "temperature": "AGENT_EVAL_TEMPERATURE",
        "max_retries": "AGENT_EVAL_MAX_RETRIES",
    }
    return Settings.model_validate(
        {field: values[key] for field, key in fields.items() if key in values}
    )
