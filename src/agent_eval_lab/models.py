"""Provider initialization, independent of tools and graph construction."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_groq import ChatGroq

from agent_eval_lab.config import Settings

DEFAULT_PROVIDER = "groq"
DEFAULT_MODEL = "openai/gpt-oss-20b"


class ModelConfigurationError(ValueError):
    """A safe configuration diagnostic without any credential contents."""

    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


def create_model(settings: Settings) -> BaseChatModel:
    """Construct ChatGroq without invoking it; called only on the live path.

    Unset Phase 1A model metadata resolves to the Phase 1B Groq defaults.
    No model discovery, credential probe, fallback or network call is performed.
    """
    provider = settings.model_provider or DEFAULT_PROVIDER
    if provider != DEFAULT_PROVIDER:
        raise ModelConfigurationError(
            "unsupported_provider", "Only the Groq provider is supported in Phase 1B."
        )
    key = settings.groq_api_key
    if key is None or not key.get_secret_value().strip():
        raise ModelConfigurationError(
            "missing_credentials", "Set GROQ_API_KEY locally."
        )
    return ChatGroq(
        model=settings.model_id or DEFAULT_MODEL,
        api_key=key,
        temperature=settings.temperature,
        timeout=settings.request_timeout,
        max_tokens=settings.max_output_tokens,
        max_retries=settings.max_retries,
        cache=False,
        model_kwargs={"parallel_tool_calls": False, "include_reasoning": False},
    )
