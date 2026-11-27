import asyncio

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
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from matrace.tracing.collector import RunTrace
    from retail_mas.database import fresh_database
    from retail_mas.src.graphs import build_graph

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
