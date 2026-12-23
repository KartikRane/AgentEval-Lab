"""Construct an agent only when a caller supplies a chat model."""

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from agent_eval_lab.tools import IT_SUPPORT_TOOLS

SYSTEM_PROMPT = (
    "You assist with a fictional IT support environment. Use the available tools "
    "as evidence for ticket facts. Never invent tickets, statuses, or details. "
    "Report missing tickets honestly and request clarification for invalid IDs "
    "or statuses. You can only read tickets; you cannot change them."
)


def create_support_agent(model: BaseChatModel) -> CompiledStateGraph:
    """Build a LangChain agent with an injected, tool-capable chat model.

    Construction does not invoke the model. Provider setup and live execution
    belong to a later phase; this module never loads settings or credentials.
    """
    return create_agent(
        model=model,
        tools=list(IT_SUPPORT_TOOLS),
        system_prompt=SYSTEM_PROMPT,
    )
