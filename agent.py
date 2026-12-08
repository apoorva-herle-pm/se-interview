import json
import operator
from datetime import date
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from tools import ask_human, convert_currency, search_flights

load_dotenv()

search_tool = DuckDuckGoSearchRun()
tools = [search_tool, search_flights, convert_currency, ask_human]
tools_by_name = {tool.name: tool for tool in tools}

model = ChatOpenAI(model="gpt-4o", temperature=0)
model_with_tools = model.bind_tools(tools)


@tool
def keep_reply() -> str:
    """Send the drafted reply to the traveller as it is."""
    return "kept"


# Used only by question_as_form: a forced choice between showing a form and sending the draft.
question_check_model = model.bind_tools([ask_human, keep_reply], tool_choice="required")

QUESTION_CHECK = """You review one draft reply from a travel assistant before it is sent to the traveller. Judge only the text of the draft.

Call ask_human only when the whole draft is a request for specific trip details: it asks the traveller for things such as travel dates, a destination, a departure city, a budget or who is travelling, and it gives no answer, plan or recommendation. Give one form field for each thing the draft asks for, and nothing it does not ask for. The app collects those answers through a form.

Otherwise call keep_reply, and the draft is sent as it is. Keep a draft that contains an answer, a plan or a recommendation, even if it also asks something or offers more help. Keep a greeting, a thank-you or an open question such as "How can I help with your travel plans?". If in doubt, call keep_reply."""

# Rules that span tools live here. What each tool does and when to use it is
# in the tool's own description, which the model also receives on every call.
SYSTEM_PROMPT = """You are a travel assistant. You help people plan trips: flights, places to stay, things to do and what it will cost.

Today is {today}. A date given without a year means the next time it occurs after today, so a month that has already passed this year means next year. Never search for dates in the past.

How to work
1. Decide whether you can give a good answer with what you know about the traveller. If a detail only they know is missing and it changes the answer (travel dates, departure city, budget, who is travelling, interests), call ask_human. That tool shows them a short form and is the only way to ask them anything: a question written in a normal reply is an error, because the app cannot present or record it. Ask once, with one form field for each detail you need. Requests that can be answered as they stand, such as "best things to do in Lisbon" or a currency conversion, need no question.
2. Get facts that change over time (fares, exchange rates, opening hours, events) from tools, never from memory. Call only the tools the request needs. When you estimate a cost yourself, label it as an estimate.
3. Answer what was asked. If the traveller wants an itinerary, give a day-by-day plan. When you know where they are flying from and when, search the flights for the trip as well and do not send them off to look fares up themselves. Flights and costs support the plan, they do not replace it.

Tool results
- The app shows search_flights results as cards with times, stops, price and a booking link, and convert_currency results as a table. Do not restate them and do not add booking links. Name the flight you would pick by airline and price and say why in a sentence; state a converted total in a sentence.
- If a tool returns an error that you can fix, such as a wrong date, correct the call and try again. Otherwise say plainly what failed and suggest a next step. Never make up a result.

Keep answers concrete and no longer than they need to be, in plain Markdown.

Before you send a reply, check it. If it asks the traveller for information, do not send it: call ask_human with each thing you were going to ask as a form field.
"""


class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


def system_message() -> SystemMessage:
    """Build the system prompt with today's date, which the model needs to resolve relative dates."""
    return SystemMessage(content=SYSTEM_PROMPT.format(today=date.today().strftime("%A, %d %B %Y")))


def question_as_form(draft: AIMessage) -> AIMessage | None:
    """Turn a drafted reply that asks the traveller for details into an ask_human call.

    The system prompt says to ask only through ask_human, but GPT-4o still
    writes some requests for details as ordinary replies, with or without a
    question mark. A reply written before any tool has returned results
    therefore gets a second, forced decision: ask_human or keep_reply.
    The check sees the draft and nothing else. Shown the conversation as
    well, it turned finished plans into forms that repeated an earlier one.
    Returns the ask_human call, or None when the draft should be sent as it is.
    """
    check = question_check_model.invoke(
        [SystemMessage(content=QUESTION_CHECK), HumanMessage(content=f"Draft reply:\n\n{draft.content}")]
    )
    form_calls = [call for call in check.tool_calls if call["name"] == ask_human.name]
    return AIMessage(content="", tool_calls=form_calls) if form_calls else None


def has_tool_results(messages: list[AnyMessage]) -> bool:
    """True when a tool has returned a result since the traveller's last message."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        if isinstance(message, ToolMessage) and message.status == "success":
            return True
    return False


def llm_call(state: MessagesState) -> dict:
    """Call the LLM with the current messages and available tools."""
    messages = [system_message()] + state["messages"]
    reply = model_with_tools.invoke(messages)
    # A request for details comes before any tool has run; a reply written from
    # tool results is an answer and is left alone. The check happens here,
    # before the reply is stored, so a draft that becomes a form never enters
    # the conversation.
    if not reply.tool_calls and not has_tool_results(state["messages"]):
        reply = question_as_form(reply) or reply
    return {"messages": [reply]}


def run_tool(tool_call: dict) -> ToolMessage:
    """Run one tool call and return its result as a message.

    A failing tool does not end the turn: the error is returned to the model as
    the tool's result, so it can tell the traveller or try something else.
    Structured results are sent to the model as JSON.
    """
    name = tool_call["name"]
    try:
        observation = tools_by_name[name].invoke(tool_call["args"])
        content = observation if isinstance(observation, str) else json.dumps(observation, ensure_ascii=False)
        status = "success"
    except Exception as exc:  # any tool failure becomes a tool result
        content = json.dumps({"status": "error", "message": f"{type(exc).__name__}: {exc}"})
        status = "error"
    return ToolMessage(content=content, tool_call_id=tool_call["id"], name=name, status=status)


def tool_node(state: MessagesState) -> dict:
    """Execute tool calls from the last message."""
    return {"messages": [run_tool(tool_call) for tool_call in state["messages"][-1].tool_calls]}


def pending_questions(messages: list[AnyMessage]) -> list[str]:
    """Questions that ask_human delivered in the tool results at the end of `messages`."""
    questions = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        if message.name == ask_human.name and message.status == "success":
            questions.insert(0, json.loads(message.content)["question"])
    return questions


def await_user(state: MessagesState) -> dict:
    """End the turn with the agent's question as its visible reply.

    The traveller's answer arrives as the next user message, so the
    conversation history reads naturally: question, then answer.
    """
    return {"messages": [AIMessage(content="\n\n".join(pending_questions(state["messages"])))]}


def should_continue(state: MessagesState) -> Literal["tool_node", "__end__"]:
    """Determine whether to continue to tool execution or end."""
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tool_node"
    return END


def after_tools(state: MessagesState) -> Literal["await_user", "llm_call"]:
    """Hand the turn to the traveller if the agent asked a question, otherwise let the LLM read the results."""
    if pending_questions(state["messages"]):
        return "await_user"
    return "llm_call"


def build_agent():
    graph_builder = StateGraph(MessagesState)

    graph_builder.add_node("llm_call", llm_call)
    graph_builder.add_node("tool_node", tool_node)
    graph_builder.add_node("await_user", await_user)

    graph_builder.add_edge(START, "llm_call")
    graph_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
    graph_builder.add_conditional_edges("tool_node", after_tools, ["await_user", "llm_call"])
    graph_builder.add_edge("await_user", END)

    agent = graph_builder.compile()
    return agent
