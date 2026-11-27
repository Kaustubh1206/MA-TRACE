"""Specialized agents and deterministic retail nodes."""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from ..agents.decision import decide
from ..agents.supervisor import classify_intent
from .objects import Decision, Execution, Identity, IdentityDetails, Intent, OrderAssessment, PolicySelection, Task
from .prompts import IDENTITY_PROMPT, ORDER_PROMPT, POLICY_PROMPT
from .retail_rules import ACTION_BY_INTENT, POLICY_BY_INTENT, policy_topic, requested_action, transaction_details
from .state import PendingAgent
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


IDENTITY_FIELDS = ("order_id", "email", "zip_code")
DETAIL_PATTERNS = {
    "order_id": r"ORD-\d+",
    "email": r"[^\s@]+@[^\s@]+\.[^\s@,;]+",
    "zip_code": r"\d{5}",
}


def missing_details(task):
    return [name for name in IDENTITY_FIELDS if not (getattr(task, name) or "").strip()]


def ask(component: PendingAgent, question, fields=(), *, transaction=None):
    return {
        "pending_agent": component,
        "clarification_question": question,
        "clarification_request": {
            "requesting_component": component, "pending_agent": component, "question": question,
            "expected_fields": list(fields), "transaction": transaction,
        },
    }


def order_ids(query):
    return set(re.findall(r"\bORD-\d+\b", query.upper()))


def explicit_details(text, fields):
    for key in fields:
        if re.fullmatch(DETAIL_PATTERNS[key], text, re.IGNORECASE):
            return {key: text}
    details = {}
    for part in re.split(r"[,;\n]", text):
        key, _, value = part.partition(":")
        key = key.strip().casefold()
        if key not in fields or key in details:
            return None
        details[key] = value.strip()
    return details


def supervisor(task, intent=None, clarification_reply=None, *, supervisor_model, trace_id, interactive):
    updates = {}
    if clarification_reply is None:
        intent = classify_intent(task.query, supervisor_model)
        action = requested_action(task.query, task.order_id)
        if intent in ACTION_BY_INTENT and ACTION_BY_INTENT[intent] != action:
            intent = "clarify"
        updates = {"intent": intent, "requested_action": action, "trace_id": trace_id}

    if interactive and intent not in ("public_policy", "clarify") and "order_id" in missing_details(task):
        referenced = order_ids(task.query)
        if len(referenced) == 1:
            updates["task"] = task.model_copy(update={"order_id": next(iter(referenced))})
        else:
            updates |= ask(
                "supervisor", "Which order is this about? Please supply the missing order details.",
                missing_details(task),
            )
    return updates


def identity_verification(task, clarification_reply=None, *, db, trace, specialist_model):
    missing = missing_details(task)
    text = clarification_reply.get("text") if clarification_reply else None
    updates = {}
    if missing and specialist_model is not None and (text or clarification_reply is None):
        source = text or task.query
        details = structured(specialist_model, IdentityDetails, IDENTITY_PROMPT, source)
        # Extract only values that were actually supplied by the customer.
        for key, value in details.model_dump(exclude_none=True).items():
            value = value.strip()
            if key in missing and value and value.casefold() in source.casefold():
                updates[key] = value
    verified_task = task.model_copy(update=updates) if updates else task
    identity = call_tool(trace, "verify_identity", verify_identity, {"task": verified_task}, db=db)
    state = {"identity_state": identity}
    if updates:
        state["task"] = verified_task
    if identity.status == "missing_details":
        state |= ask(
            "identity_verification", "Please supply the missing order ID, email, or ZIP code.",
            missing_details(verified_task),
        )
    return state


def clarification(task, clarification_request):
    request = clarification_request
    reply = interrupt(request)
    updates = {
        "pending_agent": None, "clarification_question": None, "clarification_request": None,
        "clarification_reply": {
            "clarification_id": request["clarification_id"], "pending_agent": request["pending_agent"],
            "status": "invalid_reply", "text": None,
        },
    }
    result = updates["clarification_reply"]
    if request["transaction"]:
        value = reply.get("confirmed") if isinstance(reply, dict) and set(reply) == {"confirmed"} else reply
        if isinstance(value, str):
            value = {"yes": True, "no": False}.get(value.strip().casefold())
        if type(value) is bool:
            result["status"] = "confirmed" if value else "declined"
            if value:
                updates["confirmation"] = request["transaction"]
        return updates

    fields = request["expected_fields"]
    if isinstance(reply, str) and reply.strip():
        text = reply.strip()
        explicit = explicit_details(text, fields)
        if explicit:
            reply = explicit
        elif request["pending_agent"] == "identity_verification":
            result.update(status="free_text", text=text)
            return updates

    try:
        details = IdentityDetails.model_validate(reply)
    except ValidationError:
        return updates
    provided = {
        key: value.strip()
        for key, value in details.model_dump(exclude_none=True).items()
        if key in fields and re.fullmatch(DETAIL_PATTERNS[key], value.strip(), re.IGNORECASE)
    }
    if provided:
        result.update(status="provided", provided_fields=list(provided))
        updates["task"] = task.model_copy(update=provided)
        if "order_id" in provided:
            updates["order_choice_confirmed"] = True
    return updates


def order_and_product(
    task, intent, identity_state, clarification_reply=None, order_choice_confirmed=False, *,
    db, trace, specialist_model,
):
    updates = {}
    options = order_ids(task.query) if intent == "order_status" else set()
    if clarification_reply and "order_id" in clarification_reply.get("provided_fields", []):
        identity_state = call_tool(trace, "verify_identity", verify_identity, {"task": task}, db=db)
        updates["identity_state"] = identity_state
        if identity_state.status != "authorized":
            return updates
    elif len(options) > 1 and not order_choice_confirmed:
        return ask("order_and_product", "Which of the orders in your request should I check?", ("order_id",))

    if not identity_state.customer_id or not identity_state.order_id:
        raise ValueError("A verified customer and order are required.")
    facts = call_tool(
        trace, "get_order_and_product", get_order_and_product,
        {"order_id": identity_state.order_id, "customer_id": identity_state.customer_id}, db=db,
    )
    if specialist_model is not None:
        assessment = structured(specialist_model, OrderAssessment, ORDER_PROMPT, json.dumps(facts["order"]))
        facts["order"]["status"] = assessment.status
    return {**updates, "order_state": facts}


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


def decision(
    task, intent, order_state, policy_state, payment_state=None, decision_state=None,
    clarification_reply=None, confirmation=None, *, decision_model,
):
    if policy_state["topic"] != POLICY_BY_INTENT[intent]:
        raise ValueError("The retrieved policy does not match the requested operation.")
    if clarification_reply and clarification_reply["status"] == "declined":
        return {"clarification_notice": "The transaction was not confirmed. No action was taken."}
    updates = {}
    if decision_state is None or clarification_reply is None:
        decision_state = decide(
            task, intent, order_state["order"], order_state["product"], policy_state, payment_state, decision_model,
        )
        updates["decision_state"] = decision_state
    if decision_state.approved and decision_state.action and policy_state.get("confirmation_required"):
        transaction = transaction_details(task.order_id.strip().upper(), decision_state)
        if confirmation != transaction:
            updates |= ask(
                "decision", f"Confirm {transaction['action']} for {transaction['order_id']} "
                f"with a refund of {_usd(transaction['refund_cents'])}?", transaction=transaction,
            )
    return updates


def action_execution(task, intent, decision_state, confirmation=None, *, db, trace):
    arguments = {"task": task, "intent": intent, "decision": decision_state}
    if confirmation is not None:
        arguments["confirmation"] = confirmation
    result = call_tool(trace, "apply_action", apply_action, arguments, db=db)
    return {"execution_result": result}


def response_generation(
    task=None, intent=None, identity_state=None, order_state=None, policy_state=None,
    decision_state=None, execution_result=None, error_state=None, clarification_notice=None,
):
    if error_state:
        if error_state["component"] == "action_execution":
            message = "I couldn't confirm that the requested action succeeded."
        else:
            message = "I couldn't complete this step. Please try again."
    elif clarification_notice:
        message = clarification_notice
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
