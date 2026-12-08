"""Clarifying-question tool.

The agent calls this when it cannot answer well without something only the
traveller knows. It describes a short form: one field per missing detail,
each with a control type (date picker, date range, dropdown or text box).
The call does not block: the graph ends the turn right after it (see
`await_user` in agent.py) and the question is returned as the reply. The page
renders the form, and submitting it sends the answers as an ordinary next
message, one "Label: value" line per field. A date field takes exact days or
a flexible period ("flexible, any time from April 2027 to June 2027, for 7
nights"), because travellers often know only roughly when. Making the question a tool call,
not free text, means every clarification shows up as a tool call in traces
and can be counted and evaluated.
"""

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator


class FormField(BaseModel):
    label: str = Field(
        description="Short name of the detail, shown next to the control, for example 'Travel dates' or 'Departure city'."
    )
    type: Literal["date", "date_range", "choice", "text"] = Field(
        description=(
            "The control to show. 'date_range' for travel dates or anything with a start and an end; "
            "'date' for a single day; 'choice' for a dropdown, with the answers in options; 'text' for a text box. "
            "Both date controls also let the traveller answer with a flexible period (a span of months and a "
            "trip length) when they have no exact days, so do not add separate fields for flexibility or trip "
            "length. "
            "Prefer 'choice' whenever the likely answers can be listed and exactly one applies, such as a budget "
            "range or the number of travellers, so the traveller can answer with one click. Use 'text' when "
            "several answers can apply at once, such as interests, and for open answers such as a city."
        )
    )
    options: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="The choices of a 'choice' field: two to eight short answers. Leave empty for the other types.",
    )
    required: bool = Field(
        default=True,
        description=(
            "Set to false when the traveller may leave the field blank. A field about the traveller's "
            "interests is always optional."
        ),
    )

    @model_validator(mode="after")
    def choice_needs_options(self):
        if self.type == "choice" and len(self.options) < 2:
            raise ValueError("A 'choice' field needs at least two options.")
        return self

    @model_validator(mode="after")
    def interests_are_optional(self):
        # A trip can be planned without knowing what the traveller enjoys, so
        # this field never blocks the form, whatever the model asked for.
        if "interest" in self.label.lower():
            self.required = False
        return self


class AskHumanInput(BaseModel):
    question: str = Field(
        description=(
            "A complete question that makes sense without the form and names every detail you need, "
            "for example 'When are you travelling, where are you flying from and what is your budget?'"
        )
    )
    fields: list[FormField] = Field(
        min_length=1,
        max_length=6,
        description="One form field per detail you need. The traveller answers by filling these in.",
    )
    reason: str = Field(
        description="One sentence on why you cannot proceed without asking. Not shown to the traveller."
    )


class PendingQuestion(BaseModel):
    status: Literal["waiting_for_user"] = "waiting_for_user"
    question: str
    fields: list[FormField]
    reason: str
    note: str = "The form has been shown to the traveller. Their answers arrive as the next message."


@tool("ask_human", args_schema=AskHumanInput)
def ask_human(question: str, fields: list[FormField], reason: str) -> dict:
    """Ask the traveller for missing details by showing them a short form, and end your turn until they answer.

    Use it when a request is ambiguous or misses a detail that only the
    traveller knows and that changes the answer: travel dates, where they are
    flying from, budget, who is travelling, what they enjoy. Give one field per
    detail and pick the control that fits it. Do not use it when you can answer
    as asked or a sensible assumption will do.
    """
    return PendingQuestion(question=question, fields=fields, reason=reason).model_dump(mode="json")
