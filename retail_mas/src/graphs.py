"""Build the LangGraph workflow and run it against an isolated retail database."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from matrace.tracing.collector import RunTrace
from matrace.tracing.schemas import TraceEvent

from ..database import fresh_database
from . import nodes, routing
from .objects import Execution, Task
from .state import RetailInput, RetailState


@dataclass
class RunResult:
    state: RetailState
    database: dict
    events: list[TraceEvent]


def failure(name, error, tools):
    if any(tool["status"] == "error" for tool in tools):
        category = "tool_error"
    elif isinstance(error, (ValidationError, OutputParserException)):
        category = "invalid_model_output"
    elif isinstance(error, (KeyError, ValueError)):
        category = "invalid_state"
    else:
        category = "model_error" if name in (
            "supervisor", "identity_verification", "order_and_product", "policy", "decision",
        ) else "execution_error"
    return {"component": name, "category": category, "type": type(error).__name__}


def finish(event, updates, tools, producers):
    identity = updates.get("identity_state")
    decision = updates.get("decision_state")
    execution = updates.get("execution_result")
    status = "completed"
    if updates.get("error_state"):
        status = "failed"
    elif identity and identity.status == "missing_details":
        status = "needs_information"
    elif (identity and identity.status == "denied") or (decision and not decision.approved):
        status = "denied"
    elif execution and execution.status == "rejected":
        status = "rejected"
    history = {
        "event_id": event["event_id"], "component": event["executor"],
        "component_type": event["executor_type"], "status": status,
        "evidence_ids": [tool["event_id"] for tool in tools],
        "state_sources": event["state_sources"], "state_fields_written": list(updates),
    }
    if updates.get("error_state"):
        history["error"] = updates["error_state"]
    return {
        **updates, "agent_history": [history], "tool_history": tools,
        "state_provenance": {**producers, **dict.fromkeys(updates, event["event_id"])},
    }


def response_fields(state):
    if state.get("error_state"):
        return ("error_state",)
    if state.get("intent") == "public_policy":
        return ("intent", "policy_state")
    if state.get("intent") == "order_status":
        return ("intent", "identity_state", "order_state")
    if state.get("intent") == "clarify":
        return ("intent",)
    if not state.get("identity_state") or state["identity_state"].status != "authorized":
        return ("intent", "identity_state")
    return ("intent", "identity_state", "decision_state", "execution_result")


def build_graph(
    db: dict, trace: RunTrace, supervisor_model=None, decision_model=None, *,
    specialist_model=None, interactive=False, checkpointer=None,
):
    graph = StateGraph(RetailState, input_schema=RetailInput)

    def add_node(name, handler, required=(), optional=(), *, kind="agent"):
        def invoke(state):
            keys = optional(state) if callable(optional) else optional
            inputs = {key: state[key] for key in required}
            inputs.update({key: state[key] for key in keys if key in state})
            trace.task_id = Task.model_validate(state["task"]).task_id
            if name != "supervisor":
                trace.trace_id = state.get("trace_id", trace.trace_id)
            if "task" in inputs:
                inputs["task"] = Task.model_validate(inputs["task"])
            trace.producers.update(state.get("state_provenance", {}))

            start = len(trace.events)
            try:
                updates = trace.observe(name, kind, inputs, lambda: handler(**inputs))
            except GraphBubbleUp:
                raise
            except Exception as error:
                tools = [event for event in trace.events[start:] if event["executor_type"] == "tool"]
                updates = {"error_state": failure(name, error, tools)}
                if name == "action_execution":
                    updates["execution_result"] = Execution(
                        status="failed", action=inputs["decision_state"].action, error=type(error).__name__,
                    )
            event = trace.events[start]
            tools = [event for event in trace.events[start:] if event["executor_type"] == "tool"]
            return finish(event, updates, tools, trace.producers)

        graph.add_node(name, invoke)

    def add_route(name, target, destinations, required=(), optional=()):
        def select(state):
            trace.producers.update(state.get("state_provenance", {}))
            if state.get("error_state"):
                inputs = {"error_state": state["error_state"]}
                return trace.observe(f"{name}_route", "router", inputs, lambda: "response_generation")
            inputs = {key: state[key] for key in required}
            inputs.update({key: state[key] for key in optional if key in state})
            return trace.observe(f"{name}_route", "router", inputs, lambda: target(**inputs))

        graph.add_conditional_edges(name, select, destinations)

    add_node("supervisor", partial(nodes.supervisor, supervisor_model=supervisor_model, trace_id=trace.trace_id), ("task",))
    add_node(
        "identity_verification", partial(nodes.identity_verification, db=db, trace=trace, specialist_model=specialist_model),
        ("task",),
    )
    if interactive:
        add_node("clarification", nodes.clarification, ("task",), kind="node")
        graph.add_edge("clarification", "identity_verification")
    add_node(
        "order_and_product", partial(nodes.order_and_product, db=db, trace=trace, specialist_model=specialist_model),
        ("identity_state",),
    )
    add_node("policy", partial(nodes.policy, db=db, trace=trace, specialist_model=specialist_model), ("task", "intent"))
    add_node("payment_information", partial(nodes.payment_information, db=db, trace=trace), ("identity_state",), kind="node")
    add_node(
        "decision", partial(nodes.decision, decision_model=decision_model),
        ("task", "intent", "order_state", "policy_state"),
        lambda state: () if state["intent"] == "return_product" else ("payment_state",),
    )
    add_node(
        "action_execution", partial(nodes.action_execution, db=db, trace=trace),
        ("task", "intent", "decision_state"), kind="node",
    )
    add_node("response_generation", nodes.response_generation, ("task",), response_fields, kind="node")

    graph.add_edge(START, "supervisor")
    add_route("supervisor", routing.after_supervisor, ["policy", "identity_verification", "response_generation"], ("intent",))
    identity_targets = ["order_and_product", "response_generation"]
    if interactive:
        identity_targets.append("clarification")
    add_route(
        "identity_verification", partial(routing.after_identity, interactive=interactive), identity_targets,
        ("identity_state",), ("clarification_count",),
    )
    add_route("order_and_product", routing.after_order_lookup, ["response_generation", "policy"], ("intent",))
    add_route("policy", routing.after_policy, ["response_generation", "payment_information", "decision"], ("intent",))
    add_route("payment_information", lambda: "decision", ["decision", "response_generation"])
    add_route(
        "decision", routing.after_decision, ["action_execution", "response_generation"],
        ("decision_state", "identity_state", "requested_action", "task"),
    )
    graph.add_edge("action_execution", "response_generation")
    graph.add_edge("response_generation", END)
    return graph.compile(checkpointer=checkpointer)


def run_task(
    task: Task,
    *,
    baseline: dict | None = None,
    supervisor_model: BaseChatModel | None = None,
    specialist_model: BaseChatModel | None = None,
    decision_model: BaseChatModel | None = None,
    trace_path: Path | None = None,
) -> RunResult:
    db = fresh_database(baseline)
    trace = RunTrace(uuid4().hex, task.task_id)
    graph = build_graph(db, trace, supervisor_model, decision_model, specialist_model=specialist_model)
    try:
        state = graph.invoke({"task": task}, config={"run_name": "retail", "metadata": {"task_id": task.task_id}})
    finally:
        if trace_path is not None:
            trace.write(trace_path)
    return RunResult(state=state, database=db, events=trace.events)
