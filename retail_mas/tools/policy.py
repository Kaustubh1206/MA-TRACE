"""Pure policy decisions. Monetary values are integer USD cents."""

from datetime import date

from ..src.objects import Decision, Intent


def evaluate(
    intent: Intent, order: dict, product: dict, policy: dict, payment: dict, as_of: date
) -> Decision:
    balance = payment["paid_cents"] - payment["refunded_cents"]

    if intent == "cancel_order":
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
        if order["status"] != "returned":
            return Decision(approved=False, reason="A return must be accepted before a refund.")
        if balance <= 0:
            return Decision(approved=False, reason="There is no refundable balance.")
        action = "refund" if intent == "process_refund" else None
        return Decision(approved=True, reason="Order is eligible for a refund.", action=action, refund_cents=balance)

    raise ValueError(f"No decision policy for intent {intent}")
