"""State updates for the six retail agents and two deterministic nodes."""

from ..agents.decision import decide
from ..agents.supervisor import classify_intent
from ..tools.retail import apply_action, get_order_and_product, get_payment, get_policy, verify_identity
from .objects import Decision, Execution, Identity, Intent, Task


def supervisor(task, *, supervisor_model, trace_id):
    return {"intent": classify_intent(task.query, supervisor_model), "trace_id": trace_id}


def identity_verification(task, *, db, trace):
    identity = trace.observe("verify_identity", "tool", {"task": task}, lambda: verify_identity(db, task))
    return {"identity": identity}


def order_and_product(identity, *, db, trace):
    order_id = identity.order_id
    return trace.observe(
        "get_order_and_product", "tool", {"order_id": order_id}, lambda: get_order_and_product(db, order_id)
    )


def policy(*, db, trace):
    return {"policy": trace.observe("get_policy", "tool", {}, lambda: get_policy(db))}


def payment_information(identity, *, db, trace):
    order_id = identity.order_id
    payment = trace.observe("get_payment", "tool", {"order_id": order_id}, lambda: get_payment(db, order_id))
    return {"payment": payment}


def decision(task, intent, order, product, policy, payment, *, decision_model):
    return {"decision": decide(task, intent, order, product, policy, payment, decision_model)}


def action_execution(task, intent, decision, *, db, trace):
    try:
        result = trace.observe(
            "apply_action", "tool", {"task": task, "intent": intent, "decision": decision},
            lambda: apply_action(db, task, intent, decision),
        )
    except (KeyError, ValueError, RuntimeError) as error:
        result = Execution(status="failed", action=decision.action, error=type(error).__name__)
    return {"execution": result}


def response_generation(**inputs):
    return {"final_response": render_response(**inputs)}


def _usd(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


def render_response(
    task: Task,
    intent: Intent,
    identity: Identity | None = None,
    order: dict | None = None,
    decision: Decision | None = None,
    execution: Execution | None = None,
) -> str:
    if intent == "clarify":
        return "Please specify one request: order status, cancellation, return, refund eligibility, or refund."
    if identity is None or identity.status == "missing_details":
        return "Please provide your order ID, email, and ZIP code."
    if identity.status != "authorized":
        return "I couldn't verify your access to this order."
    order_id = task.order_id.strip().upper()
    if intent == "order_status":
        status = f"Order {order_id} is {order['status']}."
        return f"{status} Delivery date: {order['delivered_on']}." if order["delivered_on"] else status
    if decision is None:
        return "I couldn't verify the outcome of your request."
    if not decision.approved:
        return decision.reason
    if decision.action is None:
        return f"Order {order_id} is eligible for a refund of {_usd(decision.refund_cents)}."
    if (
        execution is None or execution.status != "succeeded" or not execution.transaction_id
        or execution.action != decision.action or execution.refund_cents != decision.refund_cents
    ):
        return "I couldn't confirm that the requested action succeeded."
    if execution.action == "cancel":
        refund = f" Refund issued: {_usd(execution.refund_cents)}." if execution.refund_cents else ""
        return f"Order {order_id} was canceled.{refund}"
    if execution.action == "return":
        return f"The return for order {order_id} was accepted."
    return f"A refund of {_usd(execution.refund_cents)} was issued for order {order_id}."
