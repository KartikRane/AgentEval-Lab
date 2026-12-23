"""Explicit, side-effect-free configuration loading."""

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Optional model metadata; no provider or credentials are required yet."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    model_provider: str | None = Field(default=None, min_length=1)
    model_id: str | None = Field(default=None, min_length=1)


def load_settings(
    env_file: str | Path | None = ".env",
    *,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load defaults < explicit local file < environment without mutating os.environ.

    Pass env_file=None to skip file loading. Only the exact supplied path is read;
    parent directories are never searched. Blank values fail validation.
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
    }
    return Settings.model_validate(
        {field: values[key] for field, key in fields.items() if key in values}
    )
