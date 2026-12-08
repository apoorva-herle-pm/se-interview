"""Graph behaviour, with a scripted model in place of GPT-4o."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import agent as agent_module
from helpers import calls

ASK = (
    "ask_human",
    {
        "question": "When do you want to travel, and what is your budget?",
        "fields": [
            {"label": "Travel dates", "type": "date_range"},
            {"label": "Budget", "type": "choice", "options": ["Low", "High"]},
        ],
        "reason": "No dates or budget.",
    },
)
QUESTION = ASK[1]["question"]


@tool
def lookup(query: str) -> str:
    """A stand-in tool that returns plain text."""
    return f"result for {query}"


@tool
def broken(query: str) -> str:
    """A stand-in tool that always fails."""
    raise RuntimeError("provider is down")


@pytest.fixture(autouse=True)
def extra_tools(monkeypatch):
    monkeypatch.setitem(agent_module.tools_by_name, "lookup", lookup)
    monkeypatch.setitem(agent_module.tools_by_name, "broken", broken)


def run(text: str) -> list:
    return agent_module.build_agent().invoke({"messages": [HumanMessage(content=text)]})["messages"]


def kinds(messages: list) -> list[str]:
    return [type(message).__name__ for message in messages]


def test_answers_directly_when_no_tool_is_needed(scripted):
    scripted(AIMessage(content="Lisbon is lovely in May."))

    messages = run("Is Lisbon nice in May?")

    assert kinds(messages) == ["HumanMessage", "AIMessage"]
    assert messages[-1].content == "Lisbon is lovely in May."


def test_tool_result_goes_back_to_the_model(scripted):
    model = scripted(calls(("lookup", {"query": "Lisbon"})), AIMessage(content="Here is what I found."))

    messages = run("Tell me about Lisbon")

    assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert messages[2].content == "result for Lisbon"
    assert messages[2].name == "lookup"
    assert isinstance(model.inputs[1][-1], ToolMessage)


def test_a_failing_tool_is_reported_to_the_model_and_the_turn_continues(scripted):
    scripted(calls(("broken", {"query": "x"})), AIMessage(content="The search failed, sorry."))

    messages = run("Search for x")

    failure = messages[2]
    assert failure.status == "error"
    assert json.loads(failure.content) == {"status": "error", "message": "RuntimeError: provider is down"}
    assert messages[-1].content == "The search failed, sorry."


def test_an_unknown_tool_name_is_reported_to_the_model(scripted):
    scripted(calls(("no_such_tool", {})), AIMessage(content="I could not do that."))

    messages = run("Do something")

    assert messages[2].status == "error"
    assert "no_such_tool" in messages[2].content


def test_structured_tool_output_reaches_the_model_as_json(scripted):
    scripted(calls(ASK))

    messages = run("Plan a trip to Spain")

    payload = json.loads(messages[2].content)
    assert payload["status"] == "waiting_for_user"
    assert payload["fields"] == [
        {"label": "Travel dates", "type": "date_range", "options": [], "required": True},
        {"label": "Budget", "type": "choice", "options": ["Low", "High"], "required": True},
    ]


def test_ask_human_ends_the_turn_with_the_question_as_the_reply(scripted):
    model = scripted(calls(ASK))

    messages = run("Plan a trip to Spain")

    assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert messages[-1].content == QUESTION
    assert not messages[-1].tool_calls
    assert len(model.inputs) == 1  # the model is not called again until the traveller replies


def test_other_tools_called_alongside_ask_human_still_run(scripted):
    scripted(calls(("lookup", {"query": "Spain"}), ASK))

    messages = run("Plan a trip to Spain")

    assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "ToolMessage", "AIMessage"]
    assert messages[2].content == "result for Spain"
    assert messages[-1].content == QUESTION


def test_an_invalid_ask_human_call_does_not_end_the_turn(scripted):
    dropdown_without_options = {"question": "What is your budget?", "fields": [{"label": "Budget", "type": "choice"}], "reason": "No budget."}
    model = scripted(calls(("ask_human", dropdown_without_options)), AIMessage(content="When do you want to travel?"))

    messages = run("Plan a trip to Spain")

    assert messages[2].status == "error"
    assert len(model.inputs) == 2  # the model saw the validation error and tried again
    assert messages[-1].content == "When do you want to travel?"


def test_a_question_written_as_text_becomes_a_form(scripted, question_check):
    draft = "I can help with that! When do you want to travel, and what is your budget?"
    scripted(AIMessage(content=draft))
    question_check.replies = [calls(ASK)]

    messages = run("Can you plan an itinerary?")

    assert kinds(messages) == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
    assert [call["name"] for call in messages[1].tool_calls] == ["ask_human"]
    assert messages[-1].content == QUESTION
    assert all(message.content != draft for message in messages)  # the draft was never stored
    sent_to_check = question_check.inputs[0]  # the instruction and the draft, without the conversation
    assert [type(message).__name__ for message in sent_to_check] == ["SystemMessage", "HumanMessage"]
    assert sent_to_check[0].content == agent_module.QUESTION_CHECK
    assert sent_to_check[1].content.endswith(draft)


def test_only_the_form_is_taken_from_the_check(scripted, question_check):
    scripted(AIMessage(content="When do you want to travel?"))
    question_check.replies = [calls(("keep_reply", {}), ASK)]

    messages = run("Can you plan an itinerary?")

    assert [call["name"] for call in messages[1].tool_calls] == ["ask_human"]


def test_an_answer_that_ends_with_an_offer_is_kept(scripted, question_check):
    answer = "Here is a three-day plan for Lisbon. Would you like hotel ideas as well?"
    scripted(AIMessage(content=answer))

    messages = run("Plan three days in Lisbon")

    assert kinds(messages) == ["HumanMessage", "AIMessage"]
    assert messages[-1].content == answer
    assert len(question_check.inputs) == 1


def test_a_request_for_details_without_a_question_mark_becomes_a_form_too(scripted, question_check):
    scripted(AIMessage(content="I can help, but first I need your travel dates and your budget."))
    question_check.replies = [calls(ASK)]

    messages = run("Can you plan an itinerary?")

    assert messages[-1].content == QUESTION


def test_a_direct_answer_is_checked_once_and_kept(scripted, question_check):
    scripted(AIMessage(content="Lisbon is the capital of Portugal."))

    messages = run("Capital of Portugal?")

    assert messages[-1].content == "Lisbon is the capital of Portugal."
    assert len(question_check.inputs) == 1


def test_an_answer_written_from_tool_results_is_not_checked(scripted, question_check):
    answer = "The cheapest option is 56 euros. Do you want me to look at other dates?"
    scripted(calls(("lookup", {"query": "fares"})), AIMessage(content=answer))

    messages = run("Find me a fare")

    assert messages[-1].content == answer
    assert question_check.inputs == []


def test_a_question_after_a_failed_form_call_is_still_checked(scripted, question_check):
    scripted(calls(("ask_human", {"question": "When?"})), AIMessage(content="When do you want to travel?"))
    question_check.replies = [calls(ASK)]

    messages = run("Plan a trip to Spain")

    assert messages[2].status == "error"
    assert messages[-1].content == QUESTION


def test_a_tool_call_is_not_checked(scripted, question_check):
    scripted(calls(("lookup", {"query": "Is Lisbon warm in May?"})), AIMessage(content="Yes, about 22 degrees."))

    run("Is Lisbon warm in May?")

    assert question_check.inputs == []


def test_the_system_prompt_carries_todays_date(scripted):
    model = scripted(AIMessage(content="ok"))

    run("hello")

    system = model.inputs[0][0]
    assert isinstance(system, SystemMessage)
    assert str(agent_module.date.today().year) in system.content
    assert "{today}" not in system.content
