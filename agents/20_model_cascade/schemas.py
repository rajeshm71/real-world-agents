"""Schemas for the confidence-gated model cascade -- agent #20.

`RoutedMessage` keeps two questions apart: why the gate opened
(`gate`: was the local answer confident, unsure, or not a real intent?)
and why a person has to look (`review_cause`). A row that needs review
still carries the best label available, as a suggestion only.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Gate = Literal["confident", "low_confidence", "invalid_label"]
ReviewCause = Literal[
    "bad_input",
    "local_only",
    "run_aborted",
    "cap_reached",
    "escalation_failed",
    "escalation_stopped",
    "escalation_invalid_label",
]


class Message(BaseModel):
    id: str = Field(..., min_length=1)
    text: str

    @field_validator("id", mode="before")
    @classmethod
    def _number_to_text(cls, value: Any) -> Any:
        """Ticket exports usually carry numeric ids."""
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


class LabelledMessage(BaseModel):
    text: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)


class RoutedMessage(BaseModel):
    id: str
    label: str | None = None
    status: Literal["accepted", "needs_review"]
    tier: Literal["local", "escalation"] | None = None  # who produced `label`
    gate: Gate | None = None  # None when no model was asked (bad input)
    review_cause: ReviewCause | None = None
    local_label: str | None = None
    # The local model's own probability for the label it wrote. Good for
    # RANKING answers, not a real chance of being right: see README.
    local_probability: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _consistent(self) -> RoutedMessage:
        if (self.status == "needs_review") != (self.review_cause is not None):
            raise ValueError("review_cause is set exactly when status is needs_review")
        if self.status == "accepted" and (self.label is None or self.tier is None):
            raise ValueError("an accepted message needs a label and the tier that produced it")
        if self.tier == "local" and self.status == "accepted" and self.gate != "confident":
            raise ValueError("a local answer is accepted only when the gate was confident")
        return self


class Calibration(BaseModel):
    """A threshold and everything it is only valid for."""

    local_model: str
    prompt_hash: str
    labels_hash: str
    threshold: float = Field(..., gt=0, le=1)
    target_accuracy: float = Field(..., gt=0, lt=1)
    n: int = Field(..., gt=0)
    accepted: int = Field(..., gt=0)
    accepted_correct: int = Field(..., ge=0)
    accuracy_lower_bound: float = Field(..., ge=0, le=1)
    escalation_rate: float = Field(..., ge=0, le=1)


class BatchResult(BaseModel):
    rows: list[RoutedMessage]
    # Share of readable messages the gate did not trust to the local model.
    gate_rate: float
    escalation_calls: int
    escalation_cost_usd: float | None  # None: no price known for the model
    warnings: list[str] = Field(default_factory=list)
    run_meta: dict[str, Any] = Field(default_factory=dict)
