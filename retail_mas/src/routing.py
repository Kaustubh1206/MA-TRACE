"""Conditional routes through the retail workflow."""

from .objects import Action, Decision, Identity, Intent, Task
from .retail_rules import requested_action as explicit_action


def after_supervisor(intent: Intent) -> str:
    if intent == "public_policy":
        return "policy"
    if intent == "clarify":
        return "response_generation"
    return "identity_verification"


def after_identity(identity_state: Identity, clarification_count=0, *, interactive=False) -> str:
    if identity_state.status == "authorized":
        return "order_and_product"
    if interactive and identity_state.status == "missing_details" and not clarification_count:
        return "clarification"
    return "response_generation"


def after_order_lookup(intent: Intent) -> str:
    return "response_generation" if intent == "order_status" else "policy"


def after_policy(intent: Intent) -> str:
    if intent == "public_policy":
        return "response_generation"
    if intent == "return_product":
        return "decision"
    return "payment_information"


def after_decision(
    decision_state: Decision, identity_state: Identity, requested_action: Action | None, task,
) -> str:
    if (
        identity_state.status == "authorized" and decision_state.approved
        and requested_action is not None and decision_state.action == requested_action
        and requested_action == explicit_action(Task.model_validate(task).query, identity_state.order_id)
    ):
        return "action_execution"
    return "response_generation"
