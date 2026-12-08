"""What the app records for a /chat request.

Spans are collected in memory, so no Phoenix is needed. The instrumentation is
the same one tracing.py switches on: the OpenInference LangChain instrumentor
plus the hand-written "chat" span in api.py. The scripted model is not a
LangChain model, so model-call spans are not part of these tests.
"""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from openinference.instrumentation.langchain import LangChainInstrumentor
from openinference.semconv.trace import SpanAttributes
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

import api
from helpers import calls

KIND = SpanAttributes.OPENINFERENCE_SPAN_KIND
ASK = (
    "ask_human",
    {
        "question": "When do you want to travel?",
        "fields": [{"label": "Travel dates", "type": "date_range"}],
        "reason": "No dates.",
    },
)


@pytest.fixture
def traced(monkeypatch):
    """Trace the app into memory for one test. Returns a function that lists the finished spans."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    LangChainInstrumentor().instrument(tracer_provider=provider)
    monkeypatch.setattr(api, "tracer", provider.get_tracer("tests"))
    yield exporter.get_finished_spans
    LangChainInstrumentor().uninstrument()


@pytest.fixture
def client():
    api.conversations.clear()
    return TestClient(api.app, raise_server_exceptions=False)


def roots(spans):
    return [span for span in spans if span.parent is None]


def test_a_request_is_one_trace_whose_root_holds_the_message_and_the_reply(client, scripted, traced):
    scripted(AIMessage(content="Lisbon is lovely in May."))

    body = client.post("/chat", json={"message": "Where should I go in May?"}).json()

    spans = traced()
    (root,) = roots(spans)
    assert root.name == "chat"
    assert root.attributes[KIND] == "AGENT"
    assert root.attributes[SpanAttributes.INPUT_VALUE] == "Where should I go in May?"
    assert root.attributes[SpanAttributes.OUTPUT_VALUE] == "Lisbon is lovely in May."
    assert root.attributes[SpanAttributes.SESSION_ID] == body["conversation_id"]
    assert root.status.status_code is StatusCode.OK
    assert {span.context.trace_id for span in spans} == {root.context.trace_id}
    assert "llm_call" in {span.name for span in spans}


def test_a_tool_call_is_a_tool_span_inside_the_request_trace(client, scripted, traced):
    scripted(calls(ASK))

    body = client.post("/chat", json={"message": "Plan a trip to Spain"}).json()

    spans = traced()
    (root,) = roots(spans)
    (tool,) = [span for span in spans if span.attributes.get(KIND) == "TOOL"]
    assert tool.name == "ask_human"
    assert tool.context.trace_id == root.context.trace_id
    assert tool.attributes[SpanAttributes.TOOL_NAME] == "ask_human"
    assert tool.attributes[SpanAttributes.SESSION_ID] == body["conversation_id"]
    assert json.loads(tool.attributes[SpanAttributes.OUTPUT_VALUE])["status"] == "waiting_for_user"
    parent = next(span for span in spans if span.context.span_id == tool.parent.span_id)
    assert parent.name == "tool_node"


def test_the_turns_of_a_conversation_are_separate_traces_in_one_session(client, scripted, traced):
    scripted(AIMessage(content="Lisbon."), AIMessage(content="About 500,000."))

    first = client.post("/chat", json={"message": "Capital of Portugal?"}).json()
    client.post("/chat", json={"message": "Population?", "conversation_id": first["conversation_id"]})

    turns = roots(traced())
    assert [turn.attributes[SpanAttributes.INPUT_VALUE] for turn in turns] == ["Capital of Portugal?", "Population?"]
    assert len({turn.context.trace_id for turn in turns}) == 2
    assert {turn.attributes[SpanAttributes.SESSION_ID] for turn in turns} == {first["conversation_id"]}


def test_a_failed_request_is_an_error_trace(client, scripted, traced, monkeypatch):
    def fail(messages):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(scripted(), "invoke", fail)

    assert client.post("/chat", json={"message": "hello"}).status_code == 500

    (root,) = roots(traced())
    assert root.status.status_code is StatusCode.ERROR
    assert SpanAttributes.OUTPUT_VALUE not in root.attributes
    assert [event.name for event in root.events] == ["exception"]
    assert root.events[0].attributes["exception.message"] == "model unavailable"


def test_spans_still_waiting_are_sent_when_the_server_stops(monkeypatch):
    class Provider:
        flushed = 0

        def force_flush(self):
            self.flushed += 1

    provider = Provider()
    monkeypatch.setattr(api, "tracer_provider", provider)

    with TestClient(api.app):
        assert provider.flushed == 0

    assert provider.flushed == 1


def test_the_server_stops_cleanly_with_tracing_off(monkeypatch):
    monkeypatch.setattr(api, "tracer_provider", None)

    with TestClient(api.app) as running:
        assert running.get("/health").status_code == 200
