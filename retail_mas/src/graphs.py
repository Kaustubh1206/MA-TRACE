"""Sequential retail support graph and the public entry point for isolated runs."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from matrace.tracing.collector import RunTrace
from matrace.tracing.schemas import TraceEvent

from ..database import fresh_database
from . import nodes, routing
from .objects import Task
from .state import RetailInput, RetailState


@dataclass
class RunResult:
    state: RetailState
    database: dict
    events: list[TraceEvent]


def build_graph(db: dict, trace: RunTrace, supervisor_model=None, decision_model=None):
    graph = StateGraph(RetailState, input_schema=RetailInput)

    def add_node(name, handler, required=(), optional=(), *, kind="agent"):
        def invoke(state):
            inputs = {key: state[key] for key in required}
            inputs.update({key: state[key] for key in optional if key in state})
            if "task" in inputs:
                # The Studio API supplies JSON, while the Python CLI supplies a Task.
                inputs["task"] = Task.model_validate(inputs["task"])
                trace.task_id = inputs["task"].task_id
            return trace.observe(name, kind, inputs, lambda: handler(**inputs))

        graph.add_node(name, invoke)

    def add_route(name, keys, target, destinations):
        def select(state):
            inputs = {key: state[key] for key in keys}
            return trace.observe(f"{name}_route", "router", inputs, lambda: target(**inputs))

        graph.add_conditional_edges(name, select, destinations)

    add_node(
        "supervisor", partial(nodes.supervisor, supervisor_model=supervisor_model, trace_id=trace.trace_id),
        ("task",),
    )
    add_node("identity_verification", partial(nodes.identity_verification, db=db, trace=trace), ("task",))
    add_node("order_and_product", partial(nodes.order_and_product, db=db, trace=trace), ("identity",))
    add_node("policy", partial(nodes.policy, db=db, trace=trace))
    add_node("payment_information", partial(nodes.payment_information, db=db, trace=trace), ("identity",))
    add_node(
        "decision", partial(nodes.decision, decision_model=decision_model),
        ("task", "intent", "order", "product", "policy", "payment"),
    )
    add_node(
        "action_execution", partial(nodes.action_execution, db=db, trace=trace),
        ("task", "intent", "decision"), kind="node",
    )
    add_node(
        "response_generation", nodes.response_generation, ("task", "intent"),
        ("identity", "order", "decision", "execution"), kind="node",
    )

    graph.add_edge(START, "supervisor")
    add_route("supervisor", ("intent",), routing.after_supervisor, ["response_generation", "identity_verification"])
    add_route("identity_verification", ("identity",), routing.after_identity, ["order_and_product", "response_generation"])
    add_route("order_and_product", ("intent",), routing.after_order_lookup, ["response_generation", "policy"])
    graph.add_edge("policy", "payment_information")
    graph.add_edge("payment_information", "decision")
    add_route("decision", ("decision",), routing.after_decision, ["action_execution", "response_generation"])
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
    graph = build_graph(db, trace, supervisor_model, decision_model)
    try:
        state = graph.invoke({"task": task}, config={"run_name": "retail", "metadata": {"task_id": task.task_id}})
    finally:
        if trace_path is not None:
            trace.write(trace_path)
    return RunResult(state=state, database=db, events=trace.events)
