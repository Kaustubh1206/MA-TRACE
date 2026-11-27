"""State shared by the retail graph nodes."""

from typing import TypedDict

from .objects import Decision, Execution, Identity, Intent, Task


class RetailInput(TypedDict):
    task: Task


class RetailState(RetailInput, total=False):
    trace_id: str
    intent: Intent
    identity: Identity
    order: dict
    product: dict
    policy: dict
    payment: dict
    decision: Decision
    execution: Execution
    final_response: str
