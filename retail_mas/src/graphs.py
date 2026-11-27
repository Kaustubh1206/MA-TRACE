"""Build the LangGraph workflow and run it against an isolated retail database."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import get_type_hints
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter, ValidationError

from matrace.tracing.collector import RunTrace, json_value
from matrace.tracing.schemas import TraceEvent

from ..database import fresh_database
from . import nodes, routing
from .objects import Decision, Execution, Task
from .state import RetailInput, RetailState


@dataclass
class RunResult:
    state: RetailState
    database: dict
    events: list[TraceEvent]


STATE_FIELDS = {name: TypeAdapter(annotation) for name, annotation in get_type_hints(RetailState).items()}
REQUESTERS = ("supervisor", "identity_verification", "order_and_product", "decision")


def failure(event, error, tools):
    stage = event.get("stage", "execution")
    if stage != "execution":
        category = f"invalid_{stage.split('_')[0]}"
    elif any(tool["status"] == "error" for tool in tools):
        category = "tool_error"
    elif isinstance(error, (ValidationError, OutputParserException)):
        category = "invalid_model_output"
    elif isinstance(error, (KeyError, ValueError)):
        category = "invalid_state"
    else:
        category = "model_error" if event["executor_type"] == "agent" else "execution_error"
    event["error_category"] = category
    return {
        "component": event["executor"], "invocation_id": event["event_id"], "category": category,
        "stage": stage, "type": type(error).__name__, "message": event["error_message"],
    }


def prepare_clarification(updates, state, node, interactive, maximum):
    request = updates.get("clarification_request")
    if not request:
        return
    attempts = state.get("clarification_attempts", 0)
    if not interactive or attempts >= maximum:
        notice = request["question"]
        if interactive:
            unit = "attempt" if maximum == 1 else "attempts"
            notice = f"I couldn't continue after {maximum} clarification {unit}. {notice}"
        updates.update(
            pending_agent=None, clarification_question=None, clarification_request=None,
            clarification_notice=notice,
        )
        return
    request.update(clarification_id=uuid4().hex, attempt=attempts + 1)
    updates["clarification_attempts"] = request["attempt"]
    node["clarification"] = {**request, "phase": "requested"}
    updates["clarification_history"] = [{**request, "phase": "requested", "invocation_id": node["event_id"]}]


def finish_clarification(updates, request, event):
    key = request["clarification_id"]
    reply_status = updates["clarification_reply"]["status"]
    event["clarification"]["reply_status"] = reply_status
    updates["clarification_history"] = [
        {**request, "phase": "interruption", "invocation_id": f"{key}:interruption"},
        {**request, "phase": "resume", "invocation_id": event["event_id"],
         "reply_status": reply_status},
    ]


def finish(event, updates, tools, producers):
    identity = updates.get("identity_state")
    decision = updates.get("decision_state")
    execution = updates.get("execution_result")
    status = "completed"
    if updates.get("error_state"):
        status = "failed"
    elif updates.get("clarification_request") or (identity and identity.status == "missing_details"):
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
    if state.get("clarification_notice"):
        return ("clarification_notice",)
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
    specialist_model=None, interactive=False, checkpointer=None, max_clarification_attempts=2,
):
    if max_clarification_attempts < 1:
        raise ValueError("max_clarification_attempts must be at least one.")
    graph = StateGraph(RetailState, input_schema=RetailInput)

    def add_node(name, handler, required=(), optional=(), *, writes, kind="agent"):
        def invoke(state):
            start = len(trace.events)
            request = state.get("clarification_request") if name == "clarification" else None
            trace.producers.update(state.get("state_provenance", {}))
            if name != "supervisor" or state.get("intent"):
                trace.trace_id = state.get("trace_id", trace.trace_id)
            task = state.get("task")
            task_id = task.get("task_id") if isinstance(task, dict) else getattr(task, "task_id", None)
            if isinstance(task_id, str):
                trace.task_id = task_id
            keys = optional(state) if callable(optional) else optional
            inputs = {key: state[key] for key in (*required, *keys) if key in state}
            reply = inputs.get("clarification_reply")
            if reply and reply["pending_agent"] != name:
                inputs.pop("clarification_reply")
                reply = None

            def run():
                event = trace.parent
                event["stage"] = "input_validation"
                for key in required:
                    if key not in inputs:
                        raise ValueError(f"Missing required state field: {key}")
                validated = {key: STATE_FIELDS[key].validate_python(value) for key, value in inputs.items()}
                event["stage"] = "execution"
                raw = handler(**validated)
                event["stage"] = "output_validation"
                event["output"] = json_value(raw)
                if not isinstance(raw, dict):
                    raise ValueError("Node output must be a state update dictionary.")
                updates = {key: STATE_FIELDS[key].validate_python(value) for key, value in raw.items()}
                has_output = any(key in updates for key in writes)
                resuming = name in ("supervisor", "decision") and bool(reply)
                if not (has_output or resuming or updates.get("clarification_request") or updates.get("clarification_notice")):
                    raise ValueError(f"Expected one of these state updates: {', '.join(writes)}")
                if reply:
                    updates["clarification_reply"] = None
                prepare_clarification(updates, state, event, interactive, max_clarification_attempts)
                if request:
                    finish_clarification(updates, request, event)
                return updates

            try:
                updates = trace.observe(name, kind, inputs, run, clarification=request)
            except GraphBubbleUp:
                raise
            except Exception as error:
                event = trace.events[start]
                tools = [item for item in trace.events[start:] if item["executor_type"] == "tool"]
                updates = {"error_state": failure(event, error, tools)}
                decision = inputs.get("decision_state")
                if name == "action_execution" and isinstance(decision, Decision) and decision.action:
                    updates["execution_result"] = Execution(
                        status="failed", action=decision.action, error=type(error).__name__,
                    )
            event = trace.events[start]
            tools = [item for item in trace.events[start:] if item["executor_type"] == "tool"]
            return finish(event, updates, tools, trace.producers)

        graph.add_node(name, invoke)

    def add_route(name, target, destinations, required=(), optional=()):
        def select(state):
            trace.producers.update(state.get("state_provenance", {}))
            if state.get("error_state") or state.get("clarification_notice"):
                key = "error_state" if state.get("error_state") else "clarification_notice"
                return trace.observe(f"{name}_route", "router", {key: state[key]}, lambda: "response_generation")
            if state.get("clarification_request") and name in REQUESTERS:
                return trace.observe(
                    f"{name}_route", "router", {"clarification_request": state["clarification_request"]},
                    lambda: "clarification",
                )
            inputs = {key: state[key] for key in required}
            inputs.update({key: state[key] for key in optional if key in state})
            return trace.observe(f"{name}_route", "router", inputs, lambda: target(**inputs))

        if interactive and name in REQUESTERS:
            destinations = [*destinations, "clarification"]
        graph.add_conditional_edges(name, select, destinations)

    add_node(
        "supervisor", partial(
            nodes.supervisor, supervisor_model=supervisor_model, trace_id=trace.trace_id, interactive=interactive,
        ), ("task",), ("intent", "clarification_reply"), writes=("intent",),
    )
    add_node(
        "identity_verification", partial(nodes.identity_verification, db=db, trace=trace, specialist_model=specialist_model),
        ("task",), ("clarification_reply",), writes=("identity_state",),
    )
    if interactive:
        add_node(
            "clarification", nodes.clarification, ("task", "clarification_request"),
            writes=("clarification_reply",), kind="node",
        )
        add_route(
            "clarification", routing.after_clarification, [*REQUESTERS, "response_generation"], ("clarification_reply",),
        )
    add_node(
        "order_and_product", partial(nodes.order_and_product, db=db, trace=trace, specialist_model=specialist_model),
        ("task", "intent", "identity_state"), ("clarification_reply", "order_choice_confirmed"),
        writes=("order_state", "identity_state"),
    )
    add_node(
        "policy", partial(nodes.policy, db=db, trace=trace, specialist_model=specialist_model),
        ("task", "intent"), writes=("policy_state",),
    )
    add_node(
        "payment_information", partial(nodes.payment_information, db=db, trace=trace),
        ("identity_state",), writes=("payment_state",), kind="node",
    )
    add_node(
        "decision", partial(nodes.decision, decision_model=decision_model),
        ("task", "intent", "order_state", "policy_state"),
        lambda state: (
            *(("payment_state",) if state.get("intent") != "return_product" else ()),
            *(("decision_state", "clarification_reply", "confirmation") if state.get("clarification_reply") else ()),
        ),
        writes=("decision_state",),
    )
    add_node(
        "action_execution", partial(nodes.action_execution, db=db, trace=trace),
        ("task", "intent", "decision_state"), ("confirmation",), writes=("execution_result",), kind="node",
    )
    add_node(
        "response_generation", nodes.response_generation, optional=response_fields,
        writes=("final_response",), kind="node",
    )

    graph.add_edge(START, "supervisor")
    add_route("supervisor", routing.after_supervisor, ["policy", "identity_verification", "response_generation"], ("intent",))
    add_route("identity_verification", routing.after_identity, ["order_and_product", "response_generation"], ("identity_state",))
    add_route("order_and_product", routing.after_order_lookup, ["response_generation", "policy"], ("intent", "identity_state"))
    add_route("policy", routing.after_policy, ["response_generation", "payment_information", "decision"], ("intent",))
    add_route("payment_information", lambda: "decision", ["decision", "response_generation"])
    add_route(
        "decision", routing.after_decision, ["action_execution", "response_generation"],
        ("decision_state", "identity_state", "requested_action", "task", "policy_state"), ("confirmation",),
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
