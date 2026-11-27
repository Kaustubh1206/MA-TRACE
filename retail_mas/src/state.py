"""Shared state and append-only execution histories."""

from operator import add
from typing import Annotated, Literal, Required, TypedDict

from .objects import Decision, Execution, Identity, Intent, Task

PendingAgent = Literal["supervisor", "identity_verification", "order_and_product", "decision"]


class OrderFacts(TypedDict):
    order: dict
    product: dict


class PolicyFacts(TypedDict, total=False):
    version: Required[str]
    topic: Required[str]
    confirmation_required: bool
    return_window_days: int
    non_returnable_categories: list[str]
    cancellable_status: str
    refund_requires_return: bool


class PaymentFacts(TypedDict, total=False):
    payment_id: str
    paid_cents: Required[int]
    refunded_cents: Required[int]


class RetailInput(TypedDict):
    task: Task


class RetailState(RetailInput, total=False):
    trace_id: str
    intent: Intent
    identity_state: Identity
    order_state: OrderFacts
    policy_state: PolicyFacts
    payment_state: PaymentFacts
    decision_state: Decision
    execution_result: Execution
    final_response: str
    requested_action: str | None
    pending_agent: PendingAgent | None
    clarification_question: str | None
    clarification_attempts: int
    clarification_request: dict | None
    clarification_reply: dict | None
    clarification_notice: str
    order_choice_confirmed: bool
    confirmation: dict | None
    clarification_history: Annotated[list[dict], add]
    error_state: dict
    state_provenance: dict[str, str]
    agent_history: Annotated[list[dict], add]
    tool_history: Annotated[list[dict], add]
