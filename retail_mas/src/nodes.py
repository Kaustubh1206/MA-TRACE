"""Specialized agents and deterministic retail nodes."""

import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from ..agents.decision import decide
from ..agents.supervisor import classify_intent
from .objects import Decision, Execution, Identity, IdentityDetails, Intent, OrderAssessment, PolicySelection, Task
from .prompts import IDENTITY_PROMPT, ORDER_PROMPT, POLICY_PROMPT
from .retail_rules import ACTION_BY_INTENT, POLICY_BY_INTENT, policy_topic, requested_action
from .tools import apply_action, get_order_and_product, get_payment, get_policy, verify_identity


def call_tool(trace, name, tool, arguments, **private_arguments):
    return trace.observe(
        name, "tool", arguments, lambda: tool(**arguments, **private_arguments),
    )


def structured(model, schema, prompt, content):
    result = model.with_structured_output(schema).invoke([
        SystemMessage(content=prompt), HumanMessage(content=content),
    ])
    return schema.model_validate(result)


def supervisor(task, *, supervisor_model, trace_id):
    intent = classify_intent(task.query, supervisor_model)
    action = requested_action(task.query, task.order_id)
    if intent in ACTION_BY_INTENT and ACTION_BY_INTENT[intent] != action:
        intent = "clarify"
    return {"intent": intent, "requested_action": action, "trace_id": trace_id}


def identity_verification(task, *, db, trace, specialist_model):
    updates = {}
    if specialist_model is not None:
        details = structured(specialist_model, IdentityDetails, IDENTITY_PROMPT, task.query)
        # Only accept extracted values that actually occur in the customer's request.
        for key, value in details.model_dump(exclude_none=True).items():
            if not getattr(task, key) and value.strip() and value.casefold() in task.query.casefold():
                updates[key] = value
    verified_task = task.model_copy(update=updates) if updates else task
    identity = call_tool(trace, "verify_identity", verify_identity, {"task": verified_task}, db=db)
    state = {"identity_state": identity}
    if updates:
        state["task"] = verified_task
    return state


def clarification(task):
    reply = interrupt({
        "question": "Please supply the missing order ID, email, or ZIP code.",
        "expected_fields": [key for key in ("order_id", "email", "zip_code") if not getattr(task, key)],
    })
    try:
        details = IdentityDetails.model_validate(reply)
    except ValidationError:
        return {"clarification_count": 1}
    updates = {
        key: value.strip()
        for key, value in details.model_dump(exclude_none=True).items()
        if value.strip() and not getattr(task, key)
    }
    return {"task": task.model_copy(update=updates), "clarification_count": 1}


def order_and_product(identity_state, *, db, trace, specialist_model):
    if not identity_state.customer_id or not identity_state.order_id:
        raise ValueError("A verified customer and order are required.")
    facts = call_tool(
        trace, "get_order_and_product", get_order_and_product,
        {"order_id": identity_state.order_id, "customer_id": identity_state.customer_id}, db=db,
    )
    if specialist_model is not None:
        assessment = structured(specialist_model, OrderAssessment, ORDER_PROMPT, json.dumps(facts["order"]))
        facts["order"]["status"] = assessment.status
    return {"order_state": facts}


def policy(task, intent, *, db, trace, specialist_model):
    topic = POLICY_BY_INTENT.get(intent) or policy_topic(task.query)
    if specialist_model is not None:
        topic = structured(
            specialist_model, PolicySelection, POLICY_PROMPT,
            json.dumps({"intent": intent, "request": task.query}),
        ).topic
    return {"policy_state": call_tool(trace, "get_policy", get_policy, {"topic": topic}, db=db)}


def payment_information(identity_state, *, db, trace):
    if not identity_state.customer_id or not identity_state.order_id:
        raise ValueError("A verified customer and order are required.")
    payment = call_tool(
        trace, "get_payment", get_payment, {"order_id": identity_state.order_id, "customer_id": identity_state.customer_id}, db=db,
    )
    return {"payment_state": payment}


def decision(task, intent, order_state, policy_state, payment_state=None, *, decision_model):
    if policy_state["topic"] != POLICY_BY_INTENT[intent]:
        raise ValueError("The retrieved policy does not match the requested operation.")
    result = decide(
        task, intent, order_state["order"], order_state["product"], policy_state, payment_state, decision_model,
    )
    return {"decision_state": result}


def action_execution(task, intent, decision_state, *, db, trace):
    result = call_tool(
        trace, "apply_action", apply_action, {"task": task, "intent": intent, "decision": decision_state}, db=db,
    )
    return {"execution_result": result}


def response_generation(
    task, intent=None, identity_state=None, order_state=None, policy_state=None,
    decision_state=None, execution_result=None, error_state=None,
):
    if error_state:
        if error_state["component"] == "action_execution":
            message = "I couldn't confirm that the requested action succeeded."
        else:
            message = "I couldn't complete this step. Please try again."
    elif intent == "public_policy":
        message = policy_response(policy_state)
    else:
        message = render_response(
            task, intent, identity_state, order_state["order"] if order_state else None,
            decision_state, execution_result,
        )
    return {"final_response": message}


def policy_response(policy: dict) -> str:
    if policy["topic"] == "returns":
        return f"Eligible products can be returned within {policy['return_window_days']} days of delivery."
    if policy["topic"] == "refunds":
        if policy["refund_requires_return"]:
            return "Refunds require an accepted return and a remaining refundable balance."
        return "Refunds require a remaining refundable balance."
    if policy["topic"] == "cancellations":
        return f"Orders with status '{policy['cancellable_status']}' can be canceled."
    return "Please ask about the return, refund, or cancellation policy."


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
        return "Please specify one request: order status, public policy, cancellation, return, refund eligibility, or refund."
    if identity is None or identity.status == "missing_details":
        return "Please provide your order ID, email, and ZIP code."
    if identity.status != "authorized":
        return "I couldn't verify your access to this order."
    order_id = identity.order_id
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
