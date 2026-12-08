"""The ask_human tool: the form it accepts and the result it returns."""

import pytest
from pydantic import ValidationError

from tools.ask_human import AskHumanInput, ask_human

CALL = {
    "question": "When are you travelling, where from and on what budget?",
    "fields": [
        {"label": "Travel dates", "type": "date_range"},
        {"label": "Departure city", "type": "text"},
        {"label": "Budget", "type": "choice", "options": ["Under $1,000", "$1,000 to $2,500", "Over $2,500"]},
        {"label": "Interests", "type": "text", "required": False},
    ],
    "reason": "An itinerary depends on the dates, the starting point and the budget.",
}


def test_the_result_carries_the_question_and_the_form():
    result = ask_human.invoke(CALL)

    assert result["status"] == "waiting_for_user"
    assert result["question"] == CALL["question"]
    assert result["reason"] == CALL["reason"]
    assert [(f["label"], f["type"], f["required"]) for f in result["fields"]] == [
        ("Travel dates", "date_range", True),
        ("Departure city", "text", True),
        ("Budget", "choice", True),
        ("Interests", "text", False),
    ]
    assert result["fields"][2]["options"] == ["Under $1,000", "$1,000 to $2,500", "Over $2,500"]


@pytest.mark.parametrize("label", ["Interests", "Your interests and hobbies", "INTERESTS"])
def test_an_interests_field_is_optional_whatever_the_model_asked_for(label):
    call = {**CALL, "fields": [{"label": label, "type": "text", "required": True}, {"label": "Departure city", "type": "text"}]}

    result = ask_human.invoke(call)

    assert [f["required"] for f in result["fields"]] == [False, True]


def test_a_dropdown_needs_at_least_two_options():
    for options in ([], ["Only one"]):
        call = {**CALL, "fields": [{"label": "Budget", "type": "choice", "options": options}]}
        with pytest.raises(ValidationError, match="at least two options"):
            AskHumanInput(**call)


def test_an_unknown_control_type_is_rejected():
    call = {**CALL, "fields": [{"label": "Budget", "type": "slider"}]}
    with pytest.raises(ValidationError):
        AskHumanInput(**call)


def test_a_question_needs_at_least_one_field():
    with pytest.raises(ValidationError):
        AskHumanInput(**{**CALL, "fields": []})
