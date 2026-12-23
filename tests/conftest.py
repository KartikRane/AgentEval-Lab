"""Offline-only test infrastructure; no real credentials or provider requests."""

import asyncio
import socket
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Fail on network attempts, including incidental SDK or tracing requests."""

    def denied(*args, **kwargs):
        raise AssertionError("Network access is forbidden in the offline test suite")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


class ScriptedChatModel(BaseChatModel):
    """Return scripted messages through the actual LangChain model interface."""

    responses: list[Any]
    seen: list[list[BaseMessage]] = Field(default_factory=list)
    delay: float = 0

    @property
    def _llm_type(self) -> str:
        return "offline-scripted-model"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("The runner must use the async model interface")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        index = len(self.seen)
        self.seen.append(list(messages))
        if self.delay:
            await asyncio.sleep(self.delay)
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.fixture
def model_factory():
    return ScriptedChatModel
