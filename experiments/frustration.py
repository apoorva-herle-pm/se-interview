"""Score user frustration on the traced conversations, and collect the frustrated turns as a dataset.

    poetry run python experiments/frustration.py evaluate
    poetry run python experiments/frustration.py dataset

evaluate  Runs Phoenix's User Friction evaluator on every user message that follows
          an assistant reply, and attaches each result to the root span of that turn
          as a span annotation named "user_friction".
dataset   Asks Phoenix for the spans annotated "friction", using the filter that also
          works in the Phoenix filter bar, and saves them as a Phoenix dataset.

Both read the conversations from Phoenix, so run_queries.py comes first. Without
--all-sessions they work on the conversations recorded in results/run.json only,
and the files they write under results/ never hold any other conversation.

Phoenix must be running. `evaluate` calls the judge model with OPENAI_API_KEY.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv
from phoenix.client import Client
from phoenix.client.types.spans import SpanQuery
from phoenix.evals import LLM, evaluate_dataframe
from phoenix.evals.metrics import UserFrictionEvaluator
from phoenix.evals.utils import to_annotation_dataframe

HERE = Path(__file__).parent
ANNOTATION = "user_friction"  # the name the evaluator gives its own results
# One request to the app is one trace, and its root span holds the user message and the reply.
ROOT_SPANS = "parent_id is None and session.id is not None"
TOOL_SPANS = "span_kind == 'TOOL'"
# The same text finds these spans in the filter bar of the Phoenix spans table.
FRICTION_FILTER = f"annotations['{ANNOTATION}'].label == 'friction'"
DATASET_NAME = "frustrated-interactions"
JUDGE_MODEL = "gpt-4o-mini"  # the model Phoenix reports its benchmark of this evaluator on
# More spans than the project holds. A reply of exactly this many means the read was cut short.
LIMIT = 10_000
TIMEOUT_SECONDS = 60
SCORED = ("COMPLETED", "COMPLETED WITH RETRIES")
# What is recorded with each result about the judge that produced it.
JUDGE_FACTS = ("evaluator", "arize_phoenix_evals", "model")


@dataclass(frozen=True)
class Turn:
    """One request to the app: a user message, the reply, and the conversation before it."""

    session_id: str
    number: int  # position in the conversation, from 1
    span_id: str
    trace_id: str
    user_message: str
    reply: str
    tools: tuple[str, ...]
    history: str  # what the judge is shown as the conversation before user_message


def spans_where(client, project: str, condition: str) -> pd.DataFrame:
    """The spans of the project that match a Phoenix filter expression."""
    spans = client.spans.get_spans_dataframe(
        project_identifier=project, query=SpanQuery().where(condition), limit=LIMIT, timeout=TIMEOUT_SECONDS
    )
    if len(spans) >= LIMIT:
        raise RuntimeError(f"{len(spans)} spans match `{condition}`, which is the read limit: some are missing")
    return spans


def text_of(value) -> str:
    """A span attribute as text. A turn that failed has no output, which arrives as a missing value."""
    return value if isinstance(value, str) else ""


def read_turns(client, project: str) -> list[Turn]:
    """Every turn of every conversation in the project, each with the conversation that came before it.

    The history has what the user saw: their messages and the replies. Tool calls
    appear by name only, because their arguments and results were never shown.
    """
    roots = spans_where(client, project, ROOT_SPANS)
    if roots.empty:
        return []
    tools_of = defaultdict(list)
    tool_spans = spans_where(client, project, TOOL_SPANS)
    if not tool_spans.empty:
        for _, span in tool_spans.sort_values("start_time").iterrows():
            if span["name"] not in tools_of[span["context.trace_id"]]:
                tools_of[span["context.trace_id"]].append(span["name"])

    turns = []
    by_session = roots.sort_values("start_time").groupby("attributes.session.id", sort=False)
    for session_id, spans in by_session:
        lines = []
        for number, (span_id, span) in enumerate(spans.iterrows(), start=1):
            turn = Turn(
                session_id=str(session_id),
                number=number,
                span_id=str(span_id),
                trace_id=span["context.trace_id"],
                user_message=text_of(span.get("attributes.input.value")),
                reply=text_of(span.get("attributes.output.value")),
                tools=tuple(tools_of[span["context.trace_id"]]),
                history="\n".join(lines),
            )
            turns.append(turn)
            lines.append(f"User: {turn.user_message}")
            if turn.tools:
                lines.append(f"[Assistant used tools: {', '.join(turn.tools)}]")
            if turn.reply:
                lines.append(f"Assistant: {turn.reply}")
    return turns


def judge_input(turn: Turn) -> dict:
    """The two fields the User Friction evaluator reads."""
    return {"conversation": turn.history, "user_message": turn.user_message}


def can_be_judged(turn: Turn) -> bool:
    """Friction is a reaction to the assistant, so a first message has nothing to react to."""
    return turn.number > 1


def read_annotations(client, project: str, span_ids: list[str]) -> dict[str, dict]:
    """The user_friction annotation of each span that has one, by span id."""
    if not span_ids:
        return {}
    found = client.spans.get_span_annotations_dataframe(
        span_ids=span_ids,
        project_identifier=project,
        include_annotation_names=[ANNOTATION],
        limit=LIMIT,
        timeout=TIMEOUT_SECONDS,
    )
    return {
        str(span_id): {
            "label": row["result.label"],
            "score": row["result.score"],
            "explanation": row["result.explanation"],
            "judge": {fact: (row["metadata"] or {}).get(fact) for fact in JUDGE_FACTS},
        }
        for span_id, row in found.iterrows()
    }


def friction_evaluator(model: str):
    """Phoenix's User Friction evaluator with its own prompt and labels, on an OpenAI model at temperature 0."""
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set, so the judge model cannot be called")
    return UserFrictionEvaluator(llm=LLM(provider="openai", model=model), temperature=0.0)


def judge(turns: list[Turn], evaluator, stamp: dict) -> tuple[pd.DataFrame, dict[str, str]]:
    """Run the evaluator on each turn.

    Returns the annotation rows of the turns it scored, and for each turn it
    failed on, the span id and the error. A failed turn gets no annotation: an
    empty one would read as a result.
    """
    frame = pd.DataFrame(
        [judge_input(turn) for turn in turns], index=pd.Index([turn.span_id for turn in turns], name="span_id")
    )
    results = evaluate_dataframe(
        dataframe=frame, evaluators=[evaluator], exit_on_error=False, hide_tqdm_bar=True, max_retries=2
    )
    details = results[f"{ANNOTATION}_execution_details"]
    scored = details.apply(lambda detail: detail.get("status") in SCORED)
    failed = {
        str(span_id): "; ".join(detail.get("exceptions") or ["no result"])
        for span_id, detail in details[~scored].items()
    }
    if not scored.any():
        return pd.DataFrame(), failed
    annotations = to_annotation_dataframe(dataframe=results[scored], score_names=[ANNOTATION])
    # Which judge produced the result is kept with the result.
    annotations["metadata"] = annotations["metadata"].apply(lambda metadata: {**(metadata or {}), **stamp})
    return annotations, failed


def attach_results(client, project: str, turns: list[Turn], make_evaluator, stamp: dict, rescore: bool) -> dict:
    """Judge the turns that have no result yet and log the results to Phoenix as span annotations.

    Returns how many turns were judged now and how many already had a result,
    and the errors of the turns that failed. The evaluator is only made when
    there is a turn to judge.
    """
    have = {} if rescore else read_annotations(client, project, [turn.span_id for turn in turns])
    others = sorted({str(result["judge"]["model"]) for result in have.values()} - {stamp["model"]})
    if others:
        raise RuntimeError(
            f"{len(have)} turns already have a result from {', '.join(others)}. "
            f"Add --rescore to judge them again with {stamp['model']}, or pass --model {others[0]} to keep them."
        )
    todo = [turn for turn in turns if turn.span_id not in have]
    failed = {}
    if todo:
        annotations, failed = judge(todo, make_evaluator(), stamp)
        if len(annotations):
            # sync, so that the results can be read back straight away
            client.spans.log_span_annotations_dataframe(dataframe=annotations, sync=True)
    return {"judged_now": len(todo) - len(failed), "already_judged": len(turns) - len(todo), "failed": failed}


def recorded_conversations(run_file: Path) -> dict[str, dict]:
    """The conversations of the recorded run, by the session id Phoenix knows them under."""
    conversations = json.loads(run_file.read_text())["conversations"]
    return {record["conversation_id"]: record for record in conversations if record["conversation_id"]}


def result_rows(turns: list[Turn], annotations: dict[str, dict], recorded: dict[str, dict]) -> list[dict]:
    """One row per turn of the recorded run: what was said, what the judge found, and how the turn was written.

    Turns of any other conversation are left out, whatever Phoenix holds for them.
    """
    rows = []
    for turn in turns:
        record = recorded.get(turn.session_id)
        if record is None:
            continue
        sent = record["turns"][turn.number - 1] if turn.number <= len(record["turns"]) else {}
        if sent.get("message") != turn.user_message:
            raise RuntimeError(f"turn {turn.number} of {record['id']} in Phoenix is not the message the run recorded")
        result = annotations.get(turn.span_id, {})
        rows.append(
            {
                "conversation": record["id"],
                "turn": turn.number,
                "session_id": turn.session_id,
                "trace_id": turn.trace_id,
                "span_id": turn.span_id,
                "user_message": turn.user_message,
                "written_as_frustrated": bool(sent.get("written_as_frustrated")),
                "judged": turn.span_id in annotations,
                "label": result.get("label"),
                "score": result.get("score"),
                "explanation": result.get("explanation"),
            }
        )
    return rows


def summary_of(rows: list[dict]) -> dict:
    """Counts over the result rows, and the judge compared with how each turn was written."""
    judged = [row for row in rows if row["judged"]]
    friction = [row for row in judged if row["label"] == "friction"]
    written = [row for row in rows if row["written_as_frustrated"]]
    return {
        "turns": len(rows),
        "first_turns_not_judged": sum(1 for row in rows if row["turn"] == 1),
        "judged": len(judged),
        "friction": len(friction),
        "no_friction": len(judged) - len(friction),
        "not_judged_after_first_turn": sum(1 for row in rows if row["turn"] > 1 and not row["judged"]),
        "written_as_frustrated": {
            "judged": sum(1 for row in written if row["judged"]),
            "labelled_friction": sum(1 for row in written if row["label"] == "friction"),
            "first_turns_not_judged": sum(1 for row in written if row["turn"] == 1),
        },
        "written_as_neutral": {
            "judged": sum(1 for row in judged if not row["written_as_frustrated"]),
            "labelled_friction": sum(1 for row in friction if not row["written_as_frustrated"]),
        },
    }


def written_marks(recorded: dict[str, dict]) -> dict[tuple[str, int], bool]:
    """For each message of the recorded run, by session and turn: was it written to push back on the assistant?"""
    return {
        (session_id, number): bool(sent.get("written_as_frustrated"))
        for session_id, record in recorded.items()
        for number, sent in enumerate(record["turns"], start=1)
    }


def dataset_examples(
    friction_spans: pd.DataFrame, turns: list[Turn], annotations: dict[str, dict], marks: dict[tuple[str, int], bool]
) -> list[dict]:
    """One dataset example per turn whose span Phoenix returned for the friction filter.

    The input is what the judge saw, the output is how the assistant replied to
    the frustrated message, and the ids lead back to the trace. The span id is
    also the example id, and links the example to its span in Phoenix.
    written_as_frustrated says how the message was written in the recorded run,
    so the turns the judge flagged against the script can be told apart; it is
    None for a conversation that is not part of the recorded run.
    """
    matched = {str(span_id) for span_id in friction_spans.index}
    return [
        {
            "id": turn.span_id,
            "span_id": turn.span_id,
            "input": judge_input(turn),
            "output": {"assistant_reply": turn.reply},
            "metadata": {
                "session_id": turn.session_id,
                "trace_id": turn.trace_id,
                "span_id": turn.span_id,
                "turn": turn.number,
                "explanation": annotations.get(turn.span_id, {}).get("explanation"),
                "written_as_frustrated": marks.get((turn.session_id, turn.number)),
            },
        }
        for turn in turns  # in the order the conversations happened
        if turn.span_id in matched
    ]


def save_dataset(client, name: str, examples: list[dict]):
    """Create the Phoenix dataset, or bring an existing one of that name in line with the examples.

    Because the examples carry ids, a second run with the same examples changes nothing.
    """
    return client.datasets.create_dataset(
        name=name,
        examples=examples,
        dataset_description=f"User turns that the {ANNOTATION} evaluation labelled friction. Filter: {FRICTION_FILTER}",
        timeout=TIMEOUT_SECONDS,
    )


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")


def selected(turns: list[Turn], recorded: dict[str, dict], all_sessions: bool) -> list[Turn]:
    return turns if all_sessions else [turn for turn in turns if turn.session_id in recorded]


def shortened(message: str, length: int = 70) -> str:
    line = " ".join(message.split())
    return line if len(line) <= length else line[: length - 1] + "…"


def evaluate(args, client) -> int:
    recorded = recorded_conversations(args.run)
    turns = selected(read_turns(client, args.project), recorded, args.all_sessions)
    to_judge = [turn for turn in turns if can_be_judged(turn)]
    print(f"{len(turns)} turns in {len({turn.session_id for turn in turns})} conversations, {len(to_judge)} to judge")
    if not to_judge:
        print("Nothing to judge. Run experiments/run_queries.py first, against this Phoenix project.")
        return 1

    if args.dry_run:
        first = to_judge[0]
        print("\nDry run: no model call, nothing written. For the first of them the judge would be given:")
        print(f"\nconversation:\n{first.history}\n\nuser_message:\n{first.user_message}")
        return 0

    stamp = {
        "evaluator": "phoenix.evals.metrics.UserFrictionEvaluator",
        "arize_phoenix_evals": version("arize-phoenix-evals"),
        "model": args.model,
    }
    counts = attach_results(
        client, args.project, to_judge, lambda: friction_evaluator(args.model), stamp, args.rescore
    )
    print(
        f"Judge {args.model}: {counts['judged_now']} judged now, "
        f"{counts['already_judged']} already had a result, {len(counts['failed'])} failed"
    )
    for reason in sorted(set(counts["failed"].values())):
        print(f"    failed with: {shortened(reason, 200)}")
    print()

    # What is reported is what Phoenix holds, read back, not what was just computed.
    annotations = read_annotations(client, args.project, [turn.span_id for turn in to_judge])
    rows = result_rows(turns, annotations, recorded)
    written_as_frustrated = {row["span_id"] for row in rows if row["written_as_frustrated"]}
    for turn in to_judge:
        name = recorded[turn.session_id]["id"] if turn.session_id in recorded else turn.session_id[:8]
        label = annotations.get(turn.span_id, {}).get("label", "not judged")
        written = "written as frustrated" if turn.span_id in written_as_frustrated else ""
        print(f"{name:<16} turn {turn.number}  {label:<12} {written:<22} {shortened(turn.user_message)}")
    summary = summary_of(rows)
    # The judge named in the file is the one recorded with the results in Phoenix, not the one asked for now.
    judges = {tuple(annotations[row["span_id"]]["judge"].values()) for row in rows if row["judged"]}
    if len(judges) > 1:
        raise RuntimeError("the results of the recorded run come from more than one judge; run again with --rescore")
    judge_of_run = dict(zip(JUDGE_FACTS, judges.pop())) if judges else stamp
    results = {"project": args.project, "annotation": ANNOTATION, "judge": judge_of_run, "summary": summary}
    write_json(args.out, {**results, "turns": rows})

    frustrated, neutral = summary["written_as_frustrated"], summary["written_as_neutral"]
    print(f"\nRecorded run: {summary['friction']} of {summary['judged']} judged turns are labelled friction.")
    print(
        f"Of {frustrated['judged']} judged turns written as frustrated, {frustrated['labelled_friction']} are labelled "
        f"friction; of {neutral['judged']} written as neutral, {neutral['labelled_friction']}."
    )
    print(f"Written to {args.out}")
    return 1 if counts["failed"] else 0


def dataset(args, client) -> int:
    recorded = recorded_conversations(args.run)
    turns = selected(read_turns(client, args.project), recorded, args.all_sessions)
    friction_spans = spans_where(client, args.project, FRICTION_FILTER)
    annotations = read_annotations(client, args.project, [str(span_id) for span_id in friction_spans.index])
    examples = dataset_examples(friction_spans, turns, annotations, written_marks(recorded))
    print(f"Phoenix filter: {FRICTION_FILTER}")
    print(f"{len(friction_spans)} spans match, {len(examples)} of them in the conversations selected")
    if not examples:
        print("No examples, so no dataset. Run `evaluate` first.")
        return 1

    saved = save_dataset(client, args.name, examples)
    print(f"Dataset {saved.name!r} in Phoenix now has {saved.example_count} examples")

    # The file is what Phoenix holds, read back, and only for the recorded run.
    stored = client.datasets.get_dataset(dataset=args.name, timeout=TIMEOUT_SECONDS).examples
    order = {example["id"]: position for position, example in enumerate(examples)}
    kept = sorted(
        (example for example in stored if example["metadata"].get("session_id") in recorded),
        key=lambda example: order.get(example["id"], len(order)),
    )
    content = {
        "dataset": args.name,
        "project": args.project,
        "filter": FRICTION_FILTER,
        "examples": [{key: example[key] for key in ("id", "input", "output", "metadata")} for example in kept],
    }
    write_json(args.out, content)
    print(f"{len(kept)} examples of the recorded run written to {args.out}")
    return 0


def main() -> int:
    load_dotenv()  # the OpenAI key, and the Phoenix project and address if they are set
    parser = argparse.ArgumentParser(description="User frustration evaluation on the conversations in Phoenix.")
    commands = parser.add_subparsers(dest="command", required=True)
    outputs = {"evaluate": (evaluate, "frustration.json"), "dataset": (dataset, "frustrated_dataset.json")}
    for name, (action, out) in outputs.items():
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        command.add_argument("--run", type=Path, default=HERE / "results" / "run.json")
        command.add_argument("--out", type=Path, default=HERE / "results" / out)
        command.add_argument("--project", default=os.getenv("PHOENIX_PROJECT_NAME", "travel-assistant"))
        command.add_argument("--endpoint", default=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"))
        command.add_argument(
            "--all-sessions",
            action="store_true",
            help="cover every conversation in the project, not only the recorded run",
        )
    judging = commands.choices["evaluate"]
    judging.add_argument("--model", default=JUDGE_MODEL)
    judging.add_argument("--rescore", action="store_true", help="judge again the turns that already have a result")
    judging.add_argument("--dry-run", action="store_true", help="show one judge input and stop")
    commands.choices["dataset"].add_argument("--name", default=DATASET_NAME)
    args = parser.parse_args()

    print(f"Phoenix at {args.endpoint}, project {args.project}")
    try:
        return args.action(args, Client(base_url=args.endpoint))
    except (OSError, RuntimeError, httpx.HTTPError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
