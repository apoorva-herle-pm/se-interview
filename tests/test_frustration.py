"""The frustration evaluation and the dataset built from it, without Phoenix and without a judge model."""

import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from phoenix.evals import create_evaluator
from phoenix.evals.evaluators import Score

from experiments import frustration

RESULTS = Path(__file__).parent.parent / "experiments" / "results"


class FakePhoenix:
    """Stands in for the Phoenix client: keeps spans, annotations and datasets in memory."""

    def __init__(self):
        self.spans = self.datasets = self
        self.rows: list[dict] = []
        self.annotations: dict[str, dict] = {}
        self.stored: dict[str, list[dict]] = {}

    def add_turn(self, session: str, message: str, reply: str, tools: tuple[str, ...] = ()) -> str:
        """Add one request as a root span with a child span per tool call. Returns the root span id."""
        number = sum(1 for row in self.rows if row["session"] == session and row["parent"] is None) + 1
        root, trace = f"{session}-turn{number}", f"trace-{session}-{number}"
        row = {"id": root, "trace": trace, "session": session, "parent": None, "name": "chat", "kind": "AGENT"}
        self.rows.append({**row, "input": message, "output": reply})
        for tool in tools:
            row = {"id": f"{root}-{tool}", "trace": trace, "session": session, "parent": root, "name": tool}
            self.rows.append({**row, "kind": "TOOL", "input": "{}", "output": "{}"})
        return root

    def get_spans_dataframe(self, *, project_identifier, query, limit, timeout):
        condition = query.to_dict()["filter"]["condition"]
        matches = {
            frustration.ROOT_SPANS: lambda row: row["parent"] is None,
            frustration.TOOL_SPANS: lambda row: row["kind"] == "TOOL",
            frustration.FRICTION_FILTER: lambda row: self.annotations.get(row["id"], {}).get("label") == "friction",
        }[condition]
        found = [(position, row) for position, row in enumerate(self.rows) if matches(row)]
        if not found:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "name": [row["name"] for _, row in found],
                "start_time": [pd.Timestamp("2027-01-01", tz="UTC") + pd.Timedelta(seconds=at) for at, _ in found],
                "context.trace_id": [row["trace"] for _, row in found],
                "attributes.session.id": [row["session"] for _, row in found],
                "attributes.input.value": [row["input"] for _, row in found],
                "attributes.output.value": [row["output"] for _, row in found],
            },
            index=pd.Index([row["id"] for _, row in found], name="context.span_id"),
        ).iloc[::-1]  # Phoenix returns the newest first

    def get_span_annotations_dataframe(self, *, span_ids, project_identifier, include_annotation_names, limit, timeout):
        assert include_annotation_names == [frustration.ANNOTATION]
        found = {span_id: self.annotations[span_id] for span_id in span_ids if span_id in self.annotations}
        return pd.DataFrame(
            {
                "result.label": [result["label"] for result in found.values()],
                "result.score": [result["score"] for result in found.values()],
                "result.explanation": [result["explanation"] for result in found.values()],
                "metadata": [result["metadata"] for result in found.values()],
            },
            index=pd.Index(list(found), name="span_id"),
        )

    def log_span_annotations_dataframe(self, *, dataframe, sync):
        for _, row in dataframe.iterrows():
            assert row["annotation_name"] == frustration.ANNOTATION
            self.annotations[row["span_id"]] = row.to_dict()

    def create_dataset(self, *, name, examples, dataset_description, timeout):
        self.stored[name] = [dict(example) for example in examples]
        return SimpleNamespace(name=name, example_count=len(examples))

    def get_dataset(self, *, dataset, timeout):
        examples = [{**example, "node_id": "x", "updated_at": "now"} for example in reversed(self.stored[dataset])]
        return SimpleNamespace(examples=examples)


class KeywordJudge:
    """Stands in for the judge model: "useless" in the message means friction. Records what it was shown."""

    def __init__(self):
        self.shown: list[dict] = []

        @create_evaluator(name=frustration.ANNOTATION, kind="llm", direction="minimize")
        def user_friction(conversation: str, user_message: str) -> Score:
            self.shown.append({"conversation": conversation, "user_message": user_message})
            if "judge breaks" in user_message:
                raise RuntimeError("model unavailable")
            friction = "useless" in user_message
            return Score(
                name=frustration.ANNOTATION,
                score=1.0 if friction else 0.0,
                label="friction" if friction else "no_friction",
                explanation="the message says useless" if friction else "nothing negative",
                kind="llm",
                direction="minimize",
            )

        self.evaluator = user_friction


@pytest.fixture
def judge(monkeypatch):
    fake = KeywordJudge()
    monkeypatch.setattr(frustration, "friction_evaluator", lambda model: fake.evaluator)
    return fake


@pytest.fixture
def phoenix():
    """A recorded conversation of three turns, and one more conversation that is not part of the run."""
    client = FakePhoenix()
    client.add_turn("recorded", "Find a hotel in Rome", "I cannot search hotels.", tools=("duckduckgo_search",))
    client.add_turn("other", "A private question", "A private answer.")
    client.add_turn("recorded", "This is useless.", "Sorry about that.")
    client.add_turn("other", "A private and useless reply", "Sorry.")
    client.add_turn("recorded", "Thanks anyway", "You are welcome.")
    return client


@pytest.fixture
def options(tmp_path):
    """The command line options, with the run file of the recorded conversation."""
    turns = [
        {"message": "Find a hotel in Rome", "written_as_frustrated": False},
        {"message": "This is useless.", "written_as_frustrated": True},
        {"message": "Thanks anyway", "written_as_frustrated": False},
    ]
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"conversations": [{"id": "hotel", "conversation_id": "recorded", "turns": turns}]}))
    return Namespace(
        run=run, out=tmp_path / "out.json", project="travel-assistant", all_sessions=False,
        model="fake-model", rescore=False, dry_run=False, name="frustrated-interactions",
    )  # fmt: skip


def test_the_judge_sees_the_conversation_before_a_message_and_the_message_apart(phoenix, judge, options):
    frustration.evaluate(options, phoenix)

    assert judge.shown[0] == {
        "conversation": (
            "User: Find a hotel in Rome\n"
            "[Assistant used tools: duckduckgo_search]\n"
            "Assistant: I cannot search hotels."
        ),
        "user_message": "This is useless.",
    }
    assert judge.shown[1]["conversation"].endswith("User: This is useless.\nAssistant: Sorry about that.")
    assert "private" not in json.dumps(judge.shown)


def test_results_are_attached_to_the_root_span_of_each_turn_after_the_first(phoenix, judge, options):
    assert frustration.evaluate(options, phoenix) == 0

    assert sorted(phoenix.annotations) == ["recorded-turn2", "recorded-turn3"]
    attached = phoenix.annotations["recorded-turn2"]
    assert (attached["label"], attached["score"], attached["annotator_kind"]) == ("friction", 1.0, "LLM")
    assert attached["metadata"]["model"] == "fake-model"
    assert phoenix.annotations["recorded-turn3"]["label"] == "no_friction"


def test_the_results_file_compares_the_judge_with_how_each_turn_was_written(phoenix, judge, options):
    frustration.evaluate(options, phoenix)

    results = json.loads(options.out.read_text())
    assert [(row["turn"], row["judged"], row["label"]) for row in results["turns"]] == [
        (1, False, None),
        (2, True, "friction"),
        (3, True, "no_friction"),
    ]
    assert results["turns"][1]["span_id"] == "recorded-turn2"
    assert results["summary"]["written_as_frustrated"] == {"judged": 1, "labelled_friction": 1, "first_turns_not_judged": 0}
    assert results["summary"]["written_as_neutral"] == {"judged": 1, "labelled_friction": 0}


def test_other_conversations_can_be_judged_but_never_reach_the_results_file(phoenix, judge, options):
    options.all_sessions = True

    frustration.evaluate(options, phoenix)

    assert phoenix.annotations["other-turn2"]["label"] == "friction"
    assert "private" not in options.out.read_text()
    assert {row["session_id"] for row in json.loads(options.out.read_text())["turns"]} == {"recorded"}


def test_a_second_run_judges_nothing_unless_asked_to_rescore(phoenix, judge, options):
    frustration.evaluate(options, phoenix)
    first = options.out.read_text()

    frustration.evaluate(options, phoenix)
    assert len(judge.shown) == 2
    assert options.out.read_text() == first

    # Asking for another model must not relabel results that the first model produced.
    options.model = "another-model"
    with pytest.raises(RuntimeError, match="already have a result from fake-model"):
        frustration.evaluate(options, phoenix)
    assert json.loads(options.out.read_text())["judge"]["model"] == "fake-model"

    options.rescore = True
    frustration.evaluate(options, phoenix)
    assert len(judge.shown) == 4
    assert json.loads(options.out.read_text())["judge"]["model"] == "another-model"


def test_a_turn_the_judge_fails_on_gets_no_annotation_and_is_reported(phoenix, judge, options, capsys):
    failing = phoenix.add_turn("recorded", "The judge breaks on this one", "Hm.")
    run = json.loads(options.run.read_text())
    run["conversations"][0]["turns"].append({"message": "The judge breaks on this one", "written_as_frustrated": False})
    options.run.write_text(json.dumps(run))

    assert frustration.evaluate(options, phoenix) == 1

    assert failing not in phoenix.annotations
    assert "1 failed" in capsys.readouterr().out
    summary = json.loads(options.out.read_text())["summary"]
    assert (summary["judged"], summary["not_judged_after_first_turn"]) == (2, 1)


def test_a_dry_run_calls_no_judge_and_writes_nothing(phoenix, judge, options, capsys):
    options.dry_run = True

    assert frustration.evaluate(options, phoenix) == 0

    assert judge.shown == [] and phoenix.annotations == {} and not options.out.exists()
    assert "This is useless." in capsys.readouterr().out


def test_a_conversation_that_differs_from_the_recorded_run_stops_the_evaluation(phoenix, judge, options):
    run = json.loads(options.run.read_text())
    run["conversations"][0]["turns"][2]["message"] = "Something else was sent"
    options.run.write_text(json.dumps(run))

    with pytest.raises(RuntimeError, match="not the message the run recorded"):
        frustration.evaluate(options, phoenix)


def test_the_dataset_holds_the_turns_phoenix_returns_for_the_friction_filter(phoenix, judge, options):
    frustration.evaluate(options, phoenix)

    assert frustration.dataset(options, phoenix) == 0

    (example,) = phoenix.stored["frustrated-interactions"]
    assert example["id"] == example["span_id"] == "recorded-turn2"
    assert example["input"]["user_message"] == "This is useless."
    assert example["input"]["conversation"].startswith("User: Find a hotel in Rome")
    assert example["output"] == {"assistant_reply": "Sorry about that."}
    assert example["metadata"] == {
        "session_id": "recorded",
        "trace_id": "trace-recorded-2",
        "span_id": "recorded-turn2",
        "turn": 2,
        "explanation": "the message says useless",
        "written_as_frustrated": True,
    }
    written = json.loads(options.out.read_text())
    assert written["filter"] == "annotations['user_friction'].label == 'friction'"
    assert [saved["id"] for saved in written["examples"]] == ["recorded-turn2"]


def test_other_conversations_can_join_the_dataset_but_never_reach_the_dataset_file(phoenix, judge, options):
    options.all_sessions = True
    frustration.evaluate(options, phoenix)

    frustration.dataset(options, phoenix)
    assert [example["id"] for example in phoenix.stored["frustrated-interactions"]] == ["recorded-turn2", "other-turn2"]
    assert phoenix.stored["frustrated-interactions"][1]["metadata"]["written_as_frustrated"] is None
    assert "private" not in options.out.read_text()

    options.all_sessions = False
    frustration.dataset(options, phoenix)
    assert [example["id"] for example in phoenix.stored["frustrated-interactions"]] == ["recorded-turn2"]


def test_no_dataset_is_made_before_the_evaluation_has_run(phoenix, options):
    assert frustration.dataset(options, phoenix) == 1
    assert phoenix.stored == {}


def test_the_recorded_results_point_at_root_spans_of_the_exported_run():
    spans = json.loads((RESULTS / "spans.json").read_text())
    roots = {span["context"]["span_id"]: span for span in spans if span["parent_id"] is None}
    results = json.loads((RESULTS / "frustration.json").read_text())

    assert len(results["turns"]) == len(roots)
    for row in results["turns"]:
        root = roots[row["span_id"]]
        assert root["context"]["trace_id"] == row["trace_id"]
        assert root["attributes"]["session.id"] == row["session_id"]
        assert root["attributes"]["input.value"] == row["user_message"]
        assert row["judged"] is (row["turn"] > 1)

    friction = {row["span_id"] for row in results["turns"] if row["label"] == "friction"}
    examples = json.loads((RESULTS / "frustrated_dataset.json").read_text())["examples"]
    assert {example["id"] for example in examples} == friction
