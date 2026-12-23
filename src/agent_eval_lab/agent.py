"""Provider-independent LangChain graph construction."""

from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from agent_eval_lab.tools import IT_SUPPORT_TOOLS

SYSTEM_PROMPT = (
    "You assist with a fictional IT support environment. Use the available tools "
    "as evidence for ticket facts. Never invent tickets, statuses, or details. "
    "Report missing tickets honestly and request clarification for invalid IDs "
    "or statuses. You can only read tickets; you cannot change them. "
    "Request tools sequentially, one at a time."
)


def create_support_agent(
    model: BaseChatModel, *, middleware: Sequence[AgentMiddleware] = ()
) -> CompiledStateGraph:
    """Build a graph without executing the externally supplied chat model."""
    options = {"middleware": middleware} if middleware else {}
    return create_agent(
        model=model,
        tools=list(IT_SUPPORT_TOOLS),
        system_prompt=SYSTEM_PROMPT,
        **options,
    )
