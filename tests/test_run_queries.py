"""The scripted-conversation runner and the span exporter, without a server, a model or Phoenix."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import api
from experiments.export_spans import problems_in, without_home_paths
from experiments.run_queries import merged, message_for, run_conversation
from helpers import calls

ASK = (
    "ask_human",
    {
        "question": "When do you want to travel?",
        "fields": [{"label": "Travel dates", "type": "date_range"}],
        "reason": "No dates.",
    },
)
# The next message depends on what the agent did with the first one.
REACTION = {"if_asked": {"say": "Why do I have to fill in a form?", "frustrated": True}, "otherwise": "Thanks."}


@pytest.fixture
def client():
    api.conversations.clear()
    return TestClient(api.app, raise_server_exceptions=False)


def test_the_turns_of_a_conversation_are_requests_that_share_its_id(client, scripted):
    model = scripted(AIMessage(content="Lisbon."), AIMessage(content="About 500,000."))

    record = run_conversation(client, {"id": "capital", "turns": ["Capital of Portugal?", "Population?"]})

    assert record["completed"] is True
    assert [turn["response"] for turn in record["turns"]] == ["Lisbon.", "About 500,000."]
    assert record["conversation_id"] in api.conversations
    assert [message.content for message in model.inputs[1][1:]] == ["Capital of Portugal?", "Lisbon.", "Population?"]


def test_a_form_from_the_agent_gets_the_if_asked_message(client, scripted):
    scripted(calls(ASK), AIMessage(content="Sorry. Here is a plan."))

    record = run_conversation(client, {"id": "trip", "turns": ["Plan a trip", REACTION]})

    assert record["turns"][0]["tools"] == ["ask_human"]
    assert record["turns"][1]["message"] == "Why do I have to fill in a form?"
    assert record["turns"][1]["written_as_frustrated"] is True


def test_an_answer_from_the_agent_gets_the_otherwise_message(client, scripted):
    scripted(AIMessage(content="Here is a plan."), AIMessage(content="You are welcome."))

    record = run_conversation(client, {"id": "trip", "turns": ["Plan a trip", REACTION]})

    assert record["turns"][1]["message"] == "Thanks."
    assert record["turns"][1]["written_as_frustrated"] is False


def test_a_reaction_can_depend_on_which_tool_the_agent_used():
    turn = {"if_used": "search_flights", "then": {"say": "Not that Portland.", "frustrated": True}, "otherwise": "Portland, Maine"}

    assert message_for(turn, {"tool_calls": [{"name": "search_flights"}]}) == ("Not that Portland.", True)
    assert message_for(turn, {"tool_calls": [{"name": "ask_human"}]}) == ("Portland, Maine", False)
    assert message_for(turn, {"tool_calls": []}) == ("Portland, Maine", False)


def test_a_failed_request_ends_the_conversation_and_is_recorded(client, scripted, monkeypatch):
    def fail(messages):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(scripted(), "invoke", fail)

    record = run_conversation(client, {"id": "down", "turns": ["hello", "still there?"]})

    assert record["completed"] is False
    assert record["conversation_id"] is None
    assert [turn["message"] for turn in record["turns"]] == ["hello"]
    assert "500" in record["turns"][0]["error"]


def test_a_rerun_replaces_only_the_conversations_it_ran():
    earlier = [{"id": "a", "run": 1}, {"id": "b", "run": 1}]

    assert merged(earlier, [{"id": "b", "run": 2}], ["a", "b", "c"]) == [{"id": "a", "run": 1}, {"id": "b", "run": 2}]


def test_the_query_file_holds_at_least_ten_conversations_that_can_be_sent():
    conversations = json.loads((Path(__file__).parent.parent / "experiments" / "queries.json").read_text())
    names = [conversation["id"] for conversation in conversations]

    assert len(conversations) >= 10
    assert len(set(names)) == len(names)
    for conversation in conversations:
        assert conversation["turns"]
        for turn in conversation["turns"]:
            tools = ("ask_human", "search_flights", "convert_currency", "duckduckgo_search")
            for previous in (None, *({"tool_calls": [{"name": tool}]} for tool in tools)):
                message, frustrated = message_for(turn, previous)
                assert message.strip()
                assert isinstance(frustrated, bool)


def test_home_directory_paths_are_removed_from_exported_spans():
    trace = 'File "/Users/someone/app/agent.py", line 3'
    span = {"name": "ask_human", "events": [{"attributes": {"exception.stacktrace": trace, "count": 1}}]}

    (cleaned,) = without_home_paths([span], "/Users/someone")

    assert cleaned["events"][0]["attributes"] == {"exception.stacktrace": 'File "~/app/agent.py", line 3', "count": 1}


def test_an_export_that_does_not_match_the_run_is_reported():
    record = {"turns": [{"message": "hello", "response": "hi"}, {"message": "lost", "error": "ReadTimeout"}]}
    root = {"parent_id": None, "attributes": {"input.value": "hello"}}
    child = {"parent_id": "abc", "attributes": {}}

    assert problems_in([root, child], record) == []
    assert problems_in([child], record) != []
    assert problems_in([{"parent_id": None, "attributes": {"input.value": "something else"}}], record) != []
