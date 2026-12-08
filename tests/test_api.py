"""HTTP behaviour of /chat, with a scripted model in place of GPT-4o."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

import api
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
# What the page sends when the traveller submits the form: one line per field.
ANSWERS = "Travel dates: 2027-05-03 to 2027-05-10\nBudget: Low"


@pytest.fixture
def client():
    api.conversations.clear()
    return TestClient(api.app, raise_server_exceptions=False)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_the_page_is_served_at_the_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_a_new_conversation_gets_an_id(client, scripted):
    scripted(AIMessage(content="Hello."))

    body = client.post("/chat", json={"message": "hi"}).json()

    assert body["response"] == "Hello."
    assert len(body["conversation_id"]) == 32
    assert body["tool_calls"] == []


def test_a_follow_up_sees_the_earlier_messages(client, scripted):
    model = scripted(AIMessage(content="Lisbon."), AIMessage(content="About 500,000."))

    first = client.post("/chat", json={"message": "Capital of Portugal?"}).json()
    client.post("/chat", json={"message": "Population?", "conversation_id": first["conversation_id"]})

    sent = [m.content for m in model.inputs[1] if isinstance(m, (HumanMessage, AIMessage))]
    assert sent == ["Capital of Portugal?", "Lisbon.", "Population?"]


def test_tool_calls_are_reported_for_the_current_message_only(client, scripted):
    scripted(calls(ASK), AIMessage(content="Here is a plan for May."))

    first = client.post("/chat", json={"message": "Plan a trip to Spain"}).json()
    second = client.post("/chat", json={"message": ANSWERS, "conversation_id": first["conversation_id"]}).json()

    assert first["response"] == QUESTION
    assert [call["name"] for call in first["tool_calls"]] == ["ask_human"]
    assert '"type": "date_range"' in first["tool_calls"][0]["output"]
    assert second["response"] == "Here is a plan for May."
    assert second["tool_calls"] == []


def test_the_reply_to_a_question_is_stored_as_a_user_message(client, scripted):
    model = scripted(calls(ASK), AIMessage(content="Here is a plan for May."))

    first = client.post("/chat", json={"message": "Plan a trip to Spain"}).json()
    client.post("/chat", json={"message": ANSWERS, "conversation_id": first["conversation_id"]})

    kinds = [type(m).__name__ for m in model.inputs[1]]
    assert kinds == ["SystemMessage", "HumanMessage", "AIMessage", "ToolMessage", "AIMessage", "HumanMessage"]
    assert model.inputs[1][-1].content == ANSWERS


def test_a_failed_turn_is_not_saved(client, scripted, monkeypatch):
    def fail(messages):
        raise RuntimeError("model unavailable")

    model = scripted(AIMessage(content="First answer."), AIMessage(content="Second answer."))
    first = client.post("/chat", json={"message": "one"}).json()
    conversation = {"conversation_id": first["conversation_id"]}

    working = model.invoke
    monkeypatch.setattr(model, "invoke", fail)
    assert client.post("/chat", json={"message": "two", **conversation}).status_code == 500

    monkeypatch.setattr(model, "invoke", working)
    client.post("/chat", json={"message": "two", **conversation})

    humans = [m.content for m in model.inputs[-1] if isinstance(m, HumanMessage)]
    assert humans == ["one", "two"]


def test_message_is_required(client):
    assert client.post("/chat", json={}).status_code == 422
