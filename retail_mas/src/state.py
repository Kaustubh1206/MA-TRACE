"""State shared by the retail graph nodes."""

from typing import TypedDict

from .objects import Decision, Execution, Identity, Intent, Task


class RetailState(TypedDict, total=False):
    trace_id: str
    task: Task
    intent: Intent
    identity: Identity
    order: dict
    product: dict
    policy: dict
    payment: dict
    decision: Decision
    execution: Execution
    final_response: str
