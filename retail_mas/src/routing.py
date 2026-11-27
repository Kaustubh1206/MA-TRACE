"""Branch decisions for the retail graph."""

from .objects import Decision, Identity, Intent


def after_supervisor(intent: Intent) -> str:
    if intent == "clarify":
        return "response_generation"
    return "identity_verification"


def after_identity(identity: Identity) -> str:
    if identity.status == "authorized":
        return "order_and_product"
    return "response_generation"


def after_order_lookup(intent: Intent) -> str:
    if intent == "order_status":
        return "response_generation"
    return "policy"


def after_decision(decision: Decision) -> str:
    if decision.approved and decision.action:
        return "action_execution"
    return "response_generation"
