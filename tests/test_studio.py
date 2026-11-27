import asyncio

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from matrace.tracing.collector import RunTrace
from retail_mas.database import fresh_database
from retail_mas.src.graphs import build_graph
from retail_mas.src.objects import Task
from retail_mas.src.tools import apply_action
from retail_mas.src.studio import make_studio_graph


def test_studio_runs_use_json_input_and_independent_fixtures(monkeypatch):
    monkeypatch.delenv("MA_TRACE_SUPERVISOR_MODEL", raising=False)
    monkeypatch.delenv("MA_TRACE_SPECIALIST_MODEL", raising=False)
    monkeypatch.delenv("MA_TRACE_DECISION_MODEL", raising=False)
    task = {
        "task_id": "studio-test",
        "query": "Please process my refund",
        "order_id": "ORD-006",
        "email": "maya@example.test",
        "zip_code": "10038",
    }

    async def run_twice():
        first_graph = await make_studio_graph()
        second_graph = await make_studio_graph()
        assert set(first_graph.get_input_jsonschema()["properties"]) == {"task"}
        first = await first_graph.ainvoke({"task": task})
        second = await second_graph.ainvoke({"task": task})
        return first, second

    first, second = asyncio.run(run_twice())
    assert first["execution_result"].refund_cents == second["execution_result"].refund_cents == 1800
    assert first["trace_id"] != second["trace_id"]


def test_clarification_resumes_original_request_with_preserved_provenance():
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "clarification-test"}}
    first = build_graph(fresh_database(), RunTrace("start", "test"), interactive=True, checkpointer=checkpointer)
    suspended = first.invoke({"task": {"task_id": "test", "query": "Cancel my order"}}, config)
    assert suspended["__interrupt__"][0].value["expected_fields"] == ["order_id", "email", "zip_code"]
    assert "execution_result" not in suspended

    trace = RunTrace("resume", "test")
    db = fresh_database()
    second = build_graph(db, trace, interactive=True, checkpointer=checkpointer)
    result = second.invoke(Command(resume={
        "order_id": "ORD-002", "email": "maya@example.test", "zip_code": "10038",
    }), config)
    assert result["execution_result"].refund_cents == 3600
    assert result["trace_id"] == "start"
    assert all(event["trace_id"] == "start" for event in trace.events)
    decision = next(item for item in result["agent_history"] if item["component"] == "decision")
    assert decision["state_sources"]["intent"] == suspended["state_provenance"]["intent"]
    assert len(db["transactions"]) == 1


def test_two_clarification_attempts_preserve_intent_and_correlate_events():
    class Model:
        def __init__(self):
            self.calls = []

        def with_structured_output(self, schema):
            self.schema = schema.__name__
            self.calls.append(self.schema)
            return self

        def invoke(self, messages):
            return {
                "IntentResult": {"intent": "cancel_order"},
                "IdentityDetails": {},
                "OrderAssessment": {"status": "placed"},
                "PolicySelection": {"topic": "cancellations"},
            }[self.schema]

    model = Model()
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "two-clarifications"}}
    traces = []

    def invoke(segment, input):
        trace = RunTrace(segment, "")
        traces.append(trace)
        graph = build_graph(
            fresh_database(), trace, supervisor_model=model, specialist_model=model,
            interactive=True, checkpointer=checkpointer,
        )
        return graph.invoke(input, config)

    first = invoke("initial", {"task": {
        "task_id": "two-clarifications", "query": "Please cancel my order", "email": "maya@example.test",
    }})
    assert first["pending_agent"] == "supervisor"
    assert first["__interrupt__"][0].value["attempt"] == 1
    second = invoke("first-reply", Command(resume={"order_id": "ORD-002"}))
    assert second["pending_agent"] == "identity_verification"
    assert second["__interrupt__"][0].value["attempt"] == 2
    last = invoke("second-reply", Command(resume={"zip_code": "10038"}))
    assert last["intent"] == first["intent"] == "cancel_order"
    assert last["task"].query == "Please cancel my order"
    assert last["pending_agent"] is last["clarification_question"] is last["clarification_reply"] is None
    assert "error_state" not in last
    assert last["execution_result"].refund_cents == 3600
    assert model.calls.count("IntentResult") == model.calls.count("IdentityDetails") == 1

    events = [event for trace in traces for event in trace.events if event["executor"] == "clarification"]
    assert [event["status"] for event in events] == ["interrupted", "completed", "interrupted", "completed"]
    assert all(event["trace_id"] == first["trace_id"] for event in events)
    assert all(event["duration_ms"] >= 0 for event in events)
    assert len({event["event_id"] for event in events}) == 4
    for pause, resume in zip(events[::2], events[1::2], strict=True):
        assert pause["clarification"]["clarification_id"] == resume["clarification"]["clarification_id"]
        assert pause["clarification"]["attempt"] == resume["clarification"]["attempt"]
    assert [entry["phase"] for entry in last["clarification_history"]] == [
        "requested", "interruption", "resume", "requested", "interruption", "resume",
    ]


def test_clarification_limit_ends_without_failure():
    trace = RunTrace("limit", "")
    graph = build_graph(
        fresh_database(), trace, interactive=True, checkpointer=InMemorySaver(), max_clarification_attempts=1,
    )
    config = {"configurable": {"thread_id": "limit"}}
    graph.invoke({"task": {"task_id": "limit", "query": "Cancel my order"}}, config)
    result = graph.invoke(Command(resume={"unexpected": 123}), config)
    assert "after 1 clarification attempt" in result["final_response"]
    assert "error_state" not in result and "execution_result" not in result
    assert result["clarification_attempts"] == 1
    assert result["clarification_history"][-1]["reply_status"] == "invalid_reply"


def test_order_clarification_rechecks_ownership():
    graph = build_graph(fresh_database(), RunTrace("choice", ""), interactive=True, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "choice"}}
    paused = graph.invoke({"task": {
        "task_id": "choice", "query": "What is the order status of ORD-001 or ORD-003?",
        "order_id": "ORD-001", "email": "maya@example.test", "zip_code": "10038",
    }}, config)
    assert paused["pending_agent"] == "order_and_product"
    result = graph.invoke(Command(resume={"order_id": "ORD-003"}), config)
    assert result["identity_state"].status == "denied"
    assert "order_state" not in result and "execution_result" not in result
    assert "couldn't verify" in result["final_response"]


def test_decision_confirmation_is_required_only_by_policy():
    for confirmed in (True, False):
        db = fresh_database()
        db["policies"]["confirmation_required"] = {"cancellations": True}
        graph = build_graph(db, RunTrace("confirmation", ""), interactive=True, checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "confirmation"}}
        task = {
            "task_id": "confirmed-cancel", "query": "Please cancel my order",
            "order_id": "ORD-002", "email": "maya@example.test", "zip_code": "10038",
        }
        paused = graph.invoke({"task": task}, config)
        assert paused["pending_agent"] == "decision"
        assert paused["__interrupt__"][0].value["transaction"] == {
            "order_id": "ORD-002", "action": "cancel", "refund_cents": 3600,
        }
        rejected = apply_action(db, Task.model_validate(task), "cancel_order", paused["decision_state"])
        assert rejected.status == "rejected"
        assert not db["transactions"]
        result = graph.invoke(Command(resume={"confirmed": confirmed}), config)
        if confirmed:
            assert result["execution_result"].refund_cents == 3600
        else:
            assert "No action was taken" in result["final_response"]
            assert "execution_result" not in result


def test_identity_can_extract_details_from_a_natural_language_reply():
    class Specialist:
        def __init__(self):
            self.extraction_inputs = []

        def with_structured_output(self, schema):
            self.schema = schema.__name__
            return self

        def invoke(self, messages):
            if self.schema == "IdentityDetails":
                text = messages[-1].content
                self.extraction_inputs.append(text)
                return {"zip_code": "10038"} if "10038" in text else {}
            return {"status": "delivered"}

    specialist = Specialist()
    graph = build_graph(
        fresh_database(), RunTrace("identity-text", ""), specialist_model=specialist,
        interactive=True, checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "identity-text"}}
    first = graph.invoke({"task": {
        "task_id": "identity-text", "query": "What is my order status?",
        "order_id": "ORD-001", "email": "maya@example.test",
    }}, config)
    assert first["pending_agent"] == "identity_verification"
    reply = "The postal code on my billing address is 10038."
    result = graph.invoke(Command(resume=reply), config)
    assert specialist.extraction_inputs == ["What is my order status?", reply]
    assert result["identity_state"].status == "authorized"
    assert "Order ORD-001 is delivered" in result["final_response"]
