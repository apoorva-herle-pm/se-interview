"""Helpers shared by the tests."""

import json
from pathlib import Path

from langchain_core.messages import AIMessage

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


def calls(*tool_calls: tuple[str, dict]) -> AIMessage:
    """An assistant message that requests the given (tool name, arguments) calls."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{i}"} for i, (name, args) in enumerate(tool_calls)],
    )


class ScriptedModel:
    """Stands in for GPT-4o: returns the given replies in order and records what it was sent."""

    def __init__(self, replies: list[AIMessage]):
        self.replies = list(replies)
        self.inputs: list[list] = []

    def invoke(self, messages):
        self.inputs.append(list(messages))
        return self.replies.pop(0)
