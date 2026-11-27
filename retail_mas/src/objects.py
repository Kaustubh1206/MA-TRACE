"""Request, decision and execution contracts shared by the graph nodes."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "order_status", "cancel_order", "return_product",
    "refund_eligibility", "process_refund", "public_policy", "clarify",
]
Action = Literal["cancel", "return", "refund"]


class Task(BaseModel):
    task_id: str
    query: str = Field(min_length=1)
    as_of: date = date(2026, 11, 27)
    order_id: str | None = None
    email: str | None = None
    zip_code: str | None = None


class IntentResult(BaseModel):
    intent: Intent


class Identity(BaseModel):
    status: Literal["authorized", "missing_details", "denied"]
    customer_id: str | None = None
    order_id: str | None = None


class Assessment(BaseModel):
    eligible: bool


class Decision(BaseModel):
    approved: bool
    reason: str
    action: Action | None = None
    refund_cents: int = Field(default=0, ge=0)
    model_assessment: Assessment | None = None


class Execution(BaseModel):
    status: Literal["succeeded", "rejected", "failed"]
    action: Action
    transaction_id: str | None = None
    refund_cents: int = Field(default=0, ge=0)
    replayed: bool = False
    error: str | None = None
    changes: dict = Field(default_factory=dict)


class IdentityDetails(BaseModel, extra="forbid"):
    order_id: str | None = None
    email: str | None = None
    zip_code: str | None = None


class OrderAssessment(BaseModel):
    status: Literal["placed", "shipped", "delivered", "returned", "canceled"]


class PolicySelection(BaseModel):
    topic: Literal["returns", "refunds", "cancellations", "unsupported"]
