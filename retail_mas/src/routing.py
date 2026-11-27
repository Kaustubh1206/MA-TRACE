"""Conditional routes through the retail workflow."""

from .objects import Action, Decision, Identity, Intent, Task
from .retail_rules import requested_action as explicit_action
from .retail_rules import transaction_details


def after_clarification(clarification_reply: dict) -> str:
    return clarification_reply["pending_agent"]


def after_supervisor(intent: Intent) -> str:
    if intent == "public_policy":
        return "policy"
    if intent == "clarify":
        return "response_generation"
    return "identity_verification"


def after_identity(identity_state: Identity) -> str:
    if identity_state.status == "authorized":
        return "order_and_product"
    return "response_generation"


def after_order_lookup(intent: Intent, identity_state: Identity) -> str:
    if identity_state.status != "authorized":
        return "response_generation"
    return "response_generation" if intent == "order_status" else "policy"


def after_policy(intent: Intent) -> str:
    if intent == "public_policy":
        return "response_generation"
    if intent == "return_product":
        return "decision"
    return "payment_information"


def after_decision(
    decision_state: Decision, identity_state: Identity, requested_action: Action | None,
    task, policy_state: dict, confirmation=None,
) -> str:
    if (
        identity_state.status == "authorized" and decision_state.approved
        and requested_action is not None and decision_state.action == requested_action
        and requested_action == explicit_action(Task.model_validate(task).query, identity_state.order_id)
        and (
            not policy_state.get("confirmation_required")
            or confirmation == transaction_details(identity_state.order_id, decision_state)
        )
    ):
        return "action_execution"
    return "response_generation"
