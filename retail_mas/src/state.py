"""Shared state and append-only execution histories."""

from operator import add
from typing import Annotated, TypedDict

from .objects import Decision, Execution, Identity, Intent, Task


class RetailInput(TypedDict):
    task: Task


class RetailState(RetailInput, total=False):
    trace_id: str
    intent: Intent
    identity_state: Identity
    order_state: dict
    policy_state: dict
    payment_state: dict
    decision_state: Decision
    execution_result: Execution
    final_response: str
    requested_action: str | None
    clarification_count: int
    error_state: dict
    state_provenance: dict[str, str]
    agent_history: Annotated[list[dict], add]
    tool_history: Annotated[list[dict], add]
