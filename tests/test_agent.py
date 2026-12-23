"""Construct the real graph with a model that cannot make network requests."""

from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel

from agent_eval_lab import agent
from agent_eval_lab.tools import IT_SUPPORT_TOOLS


class ConstructionOnlyChatModel(BaseChatModel):
    """A chat model test double that fails if generation is attempted."""

    @property
    def _llm_type(self) -> str:
        return "construction-only-test-double"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("Factory construction must not execute a model")

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def test_factory_constructs_real_graph_and_registers_tools():
    model = ConstructionOnlyChatModel()
    with patch.object(agent, "create_agent", wraps=agent.create_agent) as factory:
        graph = agent.create_support_agent(model)
    factory.assert_called_once_with(
        model=model,
        tools=list(IT_SUPPORT_TOOLS),
        system_prompt=agent.SYSTEM_PROMPT,
    )
    assert {t.name for t in factory.call_args.kwargs["tools"]} == {
        "get_ticket_status",
        "get_ticket_details",
        "search_tickets_by_status",
    }
    assert {"model", "tools"} <= set(graph.get_graph().nodes)
    assert callable(graph.invoke)
