import asyncio

from retail_mas.src.studio import make_studio_graph


def test_studio_runs_use_json_input_and_independent_fixtures(monkeypatch):
    monkeypatch.delenv("MA_TRACE_SUPERVISOR_MODEL", raising=False)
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
    assert first["execution"].refund_cents == second["execution"].refund_cents == 1800
    assert first["trace_id"] != second["trace_id"]
