"""Send the conversations in queries.json through /chat and record what came back.

Each conversation is a list of turns, and each turn is one POST /chat request,
so with tracing on every turn becomes one trace in Phoenix and the turns of a
conversation share a session. What was sent and received is written to
results/run.json together with each conversation_id, which is the session id
that export_spans.py uses to fetch the spans of this run.

The messages are written in advance. A turn is one of:

    "text"                                   a message
    {"say": "text", "frustrated": true}      a message written to push back on the assistant
    {"if_asked": turn, "otherwise": turn}    chosen by what the agent just did:
                                             "if_asked" when its last reply was
                                             a form (an ask_human call)
    {"if_used": "tool", "then": turn,        the same for any tool: "then" when the
     "otherwise": turn}                      agent called that tool for its last reply

The conditions look at the tool calls of the last reply, never at its wording,
so a scripted reaction is only sent after the thing it reacts to.

Run it against a running server:

    poetry run python experiments/run_queries.py
    poetry run python experiments/run_queries.py --only cannot-book,hotel-prices
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

HERE = Path(__file__).parent
# A turn can hold several fare searches (up to 25 s each) and model calls.
REQUEST_TIMEOUT_SECONDS = 240.0


def used(response: dict | None, tool: str) -> bool:
    """True when the agent called the tool for its last reply."""
    return any(call["name"] == tool for call in (response or {}).get("tool_calls", []))


def asked_a_question(response: dict | None) -> bool:
    """True when the agent's reply was a form: it called ask_human."""
    return used(response, "ask_human")


def message_for(turn: str | dict, previous: dict | None) -> tuple[str, bool]:
    """Return (the message to send, whether it was written to push back on the assistant)."""
    if isinstance(turn, str):
        return turn, False
    if "say" in turn:
        return turn["say"], bool(turn.get("frustrated", False))
    if "if_used" in turn:
        return message_for(turn["then"] if used(previous, turn["if_used"]) else turn["otherwise"], previous)
    return message_for(turn["if_asked"] if asked_a_question(previous) else turn["otherwise"], previous)


def run_conversation(client: httpx.Client, conversation: dict, report=lambda line: None) -> dict:
    """Send the turns of one conversation in order. A failed request ends the conversation."""
    record = {
        "id": conversation["id"],
        "about": conversation.get("about", ""),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "conversation_id": None,
        "completed": True,
        "turns": [],
    }
    previous = None
    for number, turn in enumerate(conversation["turns"], start=1):
        message, frustrated = message_for(turn, previous)
        body = {"message": message}
        if record["conversation_id"]:
            body["conversation_id"] = record["conversation_id"]
        entry = {"message": message, "written_as_frustrated": frustrated}
        record["turns"].append(entry)
        started = time.perf_counter()
        try:
            response = client.post("/chat", json=body)
            response.raise_for_status()
            previous = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # The server keeps nothing of a failed turn, so the later turns would have no context.
            entry["error"] = f"{type(exc).__name__}: {exc}"
            record["completed"] = False
            report(f"  turn {number}: FAILED  {entry['error']}")
            break
        record["conversation_id"] = previous["conversation_id"]
        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["tools"] = [call["name"] for call in previous["tool_calls"]]
        entry["response"] = previous["response"]
        report(f"  turn {number}: {entry['seconds']:>5} s  {', '.join(entry['tools']) or 'no tools'}")
    return record


def merged(earlier: list[dict], new: list[dict], order: list[str]) -> list[dict]:
    """Results of this run replace earlier results of the same conversations; the others are kept."""
    by_id = {record["id"]: record for record in earlier} | {record["id"]: record for record in new}
    return [by_id[name] for name in order if name in by_id]


def main() -> int:
    parser = argparse.ArgumentParser(description="Send the scripted conversations through /chat.")
    parser.add_argument("--base-url", default="http://localhost:8000", help="where the API runs")
    parser.add_argument("--queries", type=Path, default=HERE / "queries.json")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "run.json")
    parser.add_argument("--only", default="", help="comma-separated conversation ids, to run or rerun a few")
    args = parser.parse_args()

    conversations = json.loads(args.queries.read_text())
    wanted = {name for name in args.only.split(",") if name}
    unknown = wanted - {conversation["id"] for conversation in conversations}
    if unknown:
        print(f"No conversation with id: {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    chosen = [conversation for conversation in conversations if not wanted or conversation["id"] in wanted]

    with httpx.Client(base_url=args.base_url, timeout=REQUEST_TIMEOUT_SECONDS) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError as exc:
            print(f"The API at {args.base_url} is not answering ({type(exc).__name__}). Start it first.", file=sys.stderr)
            return 2
        records = []
        for position, conversation in enumerate(chosen, start=1):
            print(f"[{position}/{len(chosen)}] {conversation['id']}")
            records.append(run_conversation(client, conversation, report=print))

    earlier = json.loads(args.out.read_text())["conversations"] if args.out.exists() else []
    results = merged(earlier, records, [conversation["id"] for conversation in conversations])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"conversations": results}, indent=2, ensure_ascii=False) + "\n")

    failed = [record["id"] for record in records if not record["completed"]]
    requests = sum(len(record["turns"]) for record in records)
    print(f"\n{len(records)} conversations, {requests} requests, {len(failed)} failed. Written to {args.out}")
    if failed:
        print(f"Run these again with: --only {','.join(failed)}")
        return 1
    print("Spans reach Phoenix a few seconds after each reply. Then: poetry run python experiments/export_spans.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
