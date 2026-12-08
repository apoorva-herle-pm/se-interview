from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from openinference.instrumentation import using_session
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from agent import build_agent
from tracing import setup_tracing

load_dotenv()
tracer_provider = setup_tracing()
tracer = trace.get_tracer(__name__)

STATIC_DIR = Path(__file__).parent / "static"

agent = build_agent()

# Message history for each conversation, keyed by conversation_id. A turn is
# stored only after the agent finishes it, so a failed turn leaves the
# conversation as it was and can be retried. Held in process memory:
# restarting the server clears every conversation.
conversations: dict[str, list[AnyMessage]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Finished spans wait up to five seconds in a queue before they are sent.
    # Send what is waiting before the server stops. Without this, the requests
    # just before a stop or a --reload restart never reached Phoenix: the
    # tracing library's own exit hook does not run in uvicorn's reload worker
    # or after SIGTERM.
    if tracer_provider is not None:
        tracer_provider.force_flush()


app = FastAPI(
    title="LangGraph Agent API",
    description="A simple API for interacting with a LangGraph agent that can search the web",
    version="0.1.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = Field(
        default=None,
        max_length=200,
        description="Send the conversation_id from an earlier response to continue that conversation.",
    )


class ToolCallRecord(BaseModel):
    name: str
    args: dict
    output: str | None = None


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    tool_calls: list[ToolCallRecord] = []


def tool_calls_in(messages: list[AnyMessage]) -> list[ToolCallRecord]:
    """Pair each tool call the model made with the output the tool returned."""
    outputs = {
        m.tool_call_id: m.content if isinstance(m.content, str) else str(m.content)
        for m in messages
        if isinstance(m, ToolMessage)
    }
    return [
        ToolCallRecord(name=call["name"], args=call["args"], output=outputs.get(call["id"]))
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Send a message to the agent and get a response."""
    conversation_id = request.conversation_id or uuid4().hex
    history = conversations.get(conversation_id, [])
    # One span for the whole request is the root of its trace. Its input is the
    # traveller's message and its output is the reply, which is what Phoenix
    # shows per turn and what an evaluation of the conversation reads. Without
    # it the root would be the graph, whose input and output are the full
    # message history. The session id groups the turns of one conversation.
    with using_session(conversation_id), tracer.start_as_current_span("chat") as span:
        span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, OpenInferenceSpanKindValues.AGENT.value)
        span.set_attribute(SpanAttributes.SESSION_ID, conversation_id)
        span.set_attribute(SpanAttributes.INPUT_VALUE, request.message)
        result = agent.invoke({"messages": history + [HumanMessage(content=request.message)]})
        messages = result["messages"]
        span.set_attribute(SpanAttributes.OUTPUT_VALUE, messages[-1].content)
        span.set_status(Status(StatusCode.OK))
    conversations[conversation_id] = messages
    return ChatResponse(
        response=messages[-1].content,
        conversation_id=conversation_id,
        tool_calls=tool_calls_in(messages[len(history) + 1 :]),
    )


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index():
    """Serve the chat page."""
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
