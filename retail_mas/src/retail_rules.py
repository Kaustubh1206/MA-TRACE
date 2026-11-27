"""Pure policy decisions. Monetary values are integer USD cents."""

import re
from datetime import date

from .objects import Action, Decision, Intent

ACTION_BY_INTENT: dict[Intent, Action] = {
    "cancel_order": "cancel", "return_product": "return", "process_refund": "refund",
}
POLICY_BY_INTENT = {
    "cancel_order": "cancellations", "return_product": "returns",
    "process_refund": "refunds", "refund_eligibility": "refunds",
}


def transaction_details(order_id: str, decision: Decision) -> dict:
    return {"order_id": order_id, "action": decision.action, "refund_cents": decision.refund_cents}


def requested_action(query: str, order_id: str | None = None) -> Action | None:
    """Recognize a direct request independently from the model's routing output."""
    query = query.strip().casefold()
    query = re.sub(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", " ", query)
    if re.search(r"\b(?:not|don't|never|unless|if|instead|pretend|example)\b", query):
        return None
    referenced_orders = set(re.findall(r"\bord-\d+\b", query))
    if len(referenced_orders) > 1 or (
        order_id and referenced_orders and order_id.strip().casefold() not in referenced_orders
    ):
        return None
    prefix = r"^(?:please\s+|(?:can|could|would) you\s+|(?:i want to|i would like to)\s+)*"
    matches = {
        "cancel": r"cancel\s+(?:my\b|the\s+order\b|order\b|ord-\d)",
        "return": r"return\s+(?:my\b|the\b|this\b|order\b|ord-\d)",
        "refund": r"(?:refund\s+(?:me\b|my\b|the\b|order\b|ord-\d)|"
                  r"(?:issue|process|send|provide)\s+(?:me\s+)?(?:a\s+|my\s+|the\s+)?refund\b|"
                  r"i (?:want|need|would like) (?:a|my|the) refund\b)",
    }
    for action, pattern in matches.items():
        match = re.match(prefix + pattern, query)
        if match and not re.search(r"\b(?:cancel|return|refund)\b", query[match.end():]):
            return action
    return None


def policy_topic(query: str) -> str:
    matches = [
        topic for topic, pattern in (
            ("returns", r"\breturns?\b"),
            ("refunds", r"\brefunds?\b"),
            ("cancellations", r"\b(?:cancel|cancellations?)\b"),
        )
        if re.search(pattern, query.casefold())
    ]
    return matches[0] if len(matches) == 1 else "unsupported"


def evaluate(
    intent: Intent, order: dict, product: dict, policy: dict, payment: dict | None, as_of: date
) -> Decision:
    if intent != "return_product" and payment is None:
        raise ValueError("This decision requires payment information.")

    if intent == "cancel_order":
        balance = payment["paid_cents"] - payment["refunded_cents"]
        if order["status"] != policy["cancellable_status"]:
            return Decision(approved=False, reason="Only orders awaiting shipment can be canceled.")
        return Decision(approved=True, reason="Order can be canceled.", action="cancel", refund_cents=balance)

    if intent == "return_product":
        if order["status"] != "delivered" or not order["delivered_on"]:
            return Decision(approved=False, reason="Only delivered orders can be returned.")
        if not product["returnable"] or product["category"] in policy["non_returnable_categories"]:
            return Decision(approved=False, reason="This product is non-returnable.")
        age = (as_of - date.fromisoformat(order["delivered_on"])).days
        if not 0 <= age <= policy["return_window_days"]:
            return Decision(approved=False, reason="The order is outside the return window.")
        return Decision(approved=True, reason="Order can be returned.", action="return")

    if intent in ("refund_eligibility", "process_refund"):
        balance = payment["paid_cents"] - payment["refunded_cents"]
        if policy.get("refund_requires_return", True) and order["status"] != "returned":
            return Decision(approved=False, reason="A return must be accepted before a refund.")
        if balance <= 0:
            return Decision(approved=False, reason="There is no refundable balance.")
        action = "refund" if intent == "process_refund" else None
        return Decision(approved=True, reason="Order is eligible for a refund.", action=action, refund_cents=balance)

    raise ValueError(f"No decision policy for intent {intent}")
