"""Sequential retail support graph and the public entry point for isolated runs."""

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .agents import classify_intent, decide
from .database import apply_action, fresh_database, get_order_and_product, get_payment, get_policy, verify_identity
from .schemas import Decision, Execution, Identity, Intent, RetailState, Task
from .tracing import RunTrace


@dataclass
class RunResult:
    state: RetailState
    database: dict
    events: list[dict]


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


def _build_graph(db: dict, trace: RunTrace, supervisor_model, decision_model):
    graph = StateGraph(RetailState)

    def node(name, required, optional=(), *, kind="agent"):
        def register(handler):
            def invoke(state):
                inputs = {key: state[key] for key in required}
                inputs.update({key: state[key] for key in optional if key in state})
                return trace.observe(name, kind, inputs, lambda: handler(**inputs))

            graph.add_node(name, invoke)
            return handler

        return register

    def route(name, keys, target, destinations):
        def select(state):
            inputs = {key: state[key] for key in keys}
            return trace.observe(f"{name}_route", "router", inputs, lambda: target(**inputs))

        graph.add_conditional_edges(name, select, destinations)

    @node("supervisor", ("task",))
    def supervisor(task):
        return {"intent": classify_intent(task.query, supervisor_model)}

    @node("identity_verification", ("task",))
    def identity_verification(task):
        identity = trace.observe("verify_identity", "tool", {"task": task}, lambda: verify_identity(db, task))
        return {"identity": identity}

    @node("order_and_product", ("identity",))
    def order_and_product(identity):
        order_id = identity.order_id
        return trace.observe(
            "get_order_and_product", "tool", {"order_id": order_id}, lambda: get_order_and_product(db, order_id)
        )

    @node("policy", ())
    def policy():
        return {"policy": trace.observe("get_policy", "tool", {}, lambda: get_policy(db))}

    @node("payment_information", ("identity",))
    def payment_information(identity):
        order_id = identity.order_id
        payment = trace.observe("get_payment", "tool", {"order_id": order_id}, lambda: get_payment(db, order_id))
        return {"payment": payment}

    @node("decision", ("task", "intent", "order", "product", "policy", "payment"))
    def decision(task, intent, order, product, policy, payment):
        return {"decision": decide(task, intent, order, product, policy, payment, decision_model)}

    @node("action_execution", ("task", "intent", "decision"), kind="node")
    def action_execution(task, intent, decision):
        try:
            result = trace.observe(
                "apply_action", "tool", {"task": task, "intent": intent, "decision": decision},
                lambda: apply_action(db, task, intent, decision),
            )
        except (KeyError, ValueError, RuntimeError) as error:
            result = Execution(status="failed", action=decision.action, error=type(error).__name__)
        return {"execution": result}

    @node(
        "response_generation", ("task", "intent"), ("identity", "order", "decision", "execution"), kind="node"
    )
    def response_generation(**inputs):
        return {"final_response": render_response(**inputs)}

    graph.add_edge(START, "supervisor")
    route("supervisor", ("intent",), lambda intent: (
        "response_generation" if intent == "clarify" else "identity_verification"
    ), ["response_generation", "identity_verification"])
    route("identity_verification", ("identity",), lambda identity: (
        "order_and_product" if identity.status == "authorized" else "response_generation"
    ), ["order_and_product", "response_generation"])
    route("order_and_product", ("intent",), lambda intent: (
        "response_generation" if intent == "order_status" else "policy"
    ), ["response_generation", "policy"])
    graph.add_edge("policy", "payment_information")
    graph.add_edge("payment_information", "decision")
    route("decision", ("decision",), lambda decision: (
        "action_execution" if decision.approved and decision.action else "response_generation"
    ), ["action_execution", "response_generation"])
    graph.add_edge("action_execution", "response_generation")
    graph.add_edge("response_generation", END)
    return graph.compile()


def run_task(
    task: Task,
    *,
    baseline: dict | None = None,
    supervisor_model: BaseChatModel | None = None,
    decision_model: BaseChatModel | None = None,
    trace_path: Path | None = None,
) -> RunResult:
    db = fresh_database(baseline)
    trace = RunTrace(uuid4().hex, task.task_id)
    graph = _build_graph(db, trace, supervisor_model, decision_model)
    try:
        state = graph.invoke({"trace_id": trace.trace_id, "task": task})
    finally:
        if trace_path is not None:
            trace.write(trace_path)
    return RunResult(state=state, database=db, events=trace.events)
