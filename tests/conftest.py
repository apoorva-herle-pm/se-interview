"""Shared test setup. No test calls OpenAI: the model is always replaced by a scripted one."""

import os

# agent.py builds the OpenAI client at import time, which needs a key to exist.
# Setting a fake one first also guarantees a test can never spend real credit.
os.environ["OPENAI_API_KEY"] = "test-key-not-used"
# Tests must not send traces to a Phoenix that happens to be running.
os.environ["PHOENIX_TRACING"] = "off"

import pytest  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import agent as agent_module  # noqa: E402
from helpers import ScriptedModel, calls  # noqa: E402
from tools import currency  # noqa: E402


@pytest.fixture
def scripted(monkeypatch):
    """Install a ScriptedModel in the agent and return it."""

    def install(*replies: AIMessage) -> ScriptedModel:
        model = ScriptedModel(list(replies))
        monkeypatch.setattr(agent_module, "model_with_tools", model)
        return model

    return install


class ScriptedQuestionCheck:
    """Stands in for the question check: keeps every draft unless a test gives it replies."""

    def __init__(self):
        self.replies: list[AIMessage] = []
        self.inputs: list[list] = []

    def invoke(self, messages):
        self.inputs.append(list(messages))
        return self.replies.pop(0) if self.replies else calls(("keep_reply", {}))


@pytest.fixture(autouse=True)
def question_check(monkeypatch):
    """Replace the second model call that reviews replies containing a question."""
    check = ScriptedQuestionCheck()
    monkeypatch.setattr(agent_module, "question_check_model", check)
    return check


@pytest.fixture(autouse=True)
def empty_rates_cache():
    currency._cache.clear()
    yield
    currency._cache.clear()
