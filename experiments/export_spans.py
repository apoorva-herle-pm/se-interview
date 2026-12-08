"""Export from Phoenix the spans of the conversations recorded in results/run.json.

The spans are fetched with the Phoenix CLI (`px span list`), one call per
conversation, filtered by session id. The session id is the conversation_id
that run_queries.py recorded, so the export holds this run and nothing else
that happens to be in the same Phoenix project.

Needs Node.js for `npx`. Phoenix must be running.

    poetry run python experiments/export_spans.py
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
# More than one conversation can produce. A reply of exactly this many spans means the export was cut short.
LIMIT = 2000


def fetch_session_spans(session_id: str, project: str, endpoint: str) -> list[dict]:
    """All spans of one session, through the Phoenix CLI."""
    command = [
        "npx", "-y", "@arizeai/phoenix-cli", "span", "list",
        "--endpoint", endpoint, "--project", project,
        "--format", "raw", "--no-progress", "--limit", str(LIMIT),
        # Quoted, so that an id made of digits only is still matched as text.
        "--attribute", f'session.id:"{session_id}"',
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if done.returncode != 0:
        raise RuntimeError(f"px span list failed: {done.stderr.strip() or done.stdout.strip()}")
    return json.loads(done.stdout or "[]")


def without_home_paths(value, home: str):
    """Replace the home directory in every string with "~".

    A span that records an exception carries a stack trace with absolute file
    paths, and those contain the name of the account the server ran under.
    """
    if isinstance(value, str):
        return value.replace(home, "~")
    if isinstance(value, list):
        return [without_home_paths(item, home) for item in value]
    if isinstance(value, dict):
        return {key: without_home_paths(item, home) for key, item in value.items()}
    return value


def problems_in(spans: list[dict], record: dict) -> list[str]:
    """Reasons the spans fetched for one conversation do not match what was sent."""
    problems = []
    answered = [turn for turn in record["turns"] if "error" not in turn]
    roots = [span for span in spans if not span.get("parent_id")]
    if len(spans) >= LIMIT:
        problems.append(f"{len(spans)} spans, which is the fetch limit: some are missing")
    if len(roots) != len(answered):
        problems.append(f"{len(answered)} requests were answered but {len(roots)} traces were found")
    sent = sorted(turn["message"] for turn in answered)
    if sorted(span["attributes"].get("input.value") for span in roots) != sent:
        problems.append("the trace inputs are not the messages that were sent")
    return problems


def main() -> int:
    load_dotenv()  # the Phoenix project and address may be set in .env, as they are for the app
    parser = argparse.ArgumentParser(description="Export the spans of a recorded run from Phoenix.")
    parser.add_argument("--run", type=Path, default=HERE / "results" / "run.json")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "spans.json")
    parser.add_argument("--project", default=os.getenv("PHOENIX_PROJECT_NAME", "travel-assistant"))
    parser.add_argument("--endpoint", default=os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"))
    args = parser.parse_args()

    records = [record for record in json.loads(args.run.read_text())["conversations"] if record["conversation_id"]]
    exported, unmatched = [], []
    for record in records:
        try:
            spans = fetch_session_spans(record["conversation_id"], args.project, args.endpoint)
        except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as exc:
            print(f"Could not fetch spans from Phoenix at {args.endpoint}: {exc}", file=sys.stderr)
            return 2
        problems = problems_in(spans, record)
        print(f"{record['id']:<18} {len(spans):>4} spans" + "".join(f"\n    {problem}" for problem in problems))
        if problems:
            unmatched.append(record["id"])
        exported.extend(sorted(spans, key=lambda span: span["start_time"]))

    exported = without_home_paths(exported, str(Path.home()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(exported, indent=1, ensure_ascii=False) + "\n")

    kinds = Counter(span["span_kind"] for span in exported)
    traces = len({span["context"]["trace_id"] for span in exported})
    print(f"\n{len(records)} sessions, {traces} traces, {len(exported)} spans written to {args.out}")
    print("By kind: " + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items())))
    if unmatched:
        print(f"Not matching the run: {', '.join(unmatched)}. Spans arrive a few seconds after a reply; try again.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
