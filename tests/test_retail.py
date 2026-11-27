import json
from datetime import date

import httpx
import pytest
from langchain_ollama import ChatOllama

from retail_mas import graph
from retail_mas.database import FIXTURE, fresh_database, load_fixture
from retail_mas.schemas import Decision, Execution, Identity, Task
from retail_mas.src import nodes
from retail_mas.src.tools import apply_action


def task(query, order_id="ORD-001", **overrides):
    fields = {
        "task_id": "test", "query": query, "order_id": order_id,
        "email": "maya@example.test", "zip_code": "10038",
    }
    return Task(**(fields | overrides))


def test_order_status_skips_policy_payment_and_writes():
    result = graph.run_task(task("Where is my order?"))
    assert result.state["intent"] == "order_status"
    assert "2026-11-15" in result.state["final_response"]
    assert "payment_state" not in result.state
    assert result.database["transactions"] == {}


def test_cancel_refunds_and_records_the_runtime_changes(tmp_path):
    path = tmp_path / "cancel.jsonl"
    result = graph.run_task(task("Please cancel my order", "ORD-002"), trace_path=path)
    execution = result.state["execution_result"]
    assert execution.status == "succeeded"
    assert execution.refund_cents == 3600
    assert result.database["orders"]["ORD-002"]["status"] == "canceled"
    assert result.database["payments"]["ORD-002"]["refunded_cents"] == 3600
    assert result.database["transactions"]["ORD-002:cancel"]["refund_cents"] == 3600
    assert execution.changes["orders"]["before"]["status"] == "placed"
    assert execution.changes["orders"]["after"]["status"] == "canceled"
    assert "$36.00" in result.state["final_response"]

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events == result.events
    by_executor = {event["executor"]: event for event in events}
    assert by_executor["decision"]["state_sources"]["order_state"] == by_executor["order_and_product"]["event_id"]
    assert by_executor["apply_action"]["parent_event_id"] == by_executor["action_execution"]["event_id"]
    assert by_executor["decision_route"]["output"] == "action_execution"
    assert "maya@example.test" not in path.read_text()


def test_return_at_inclusive_boundary_updates_only_order_and_ledger():
    result = graph.run_task(task("Please return my lamp", as_of=date(2026, 12, 15)))
    assert result.state["execution_result"].action == "return"
    assert result.database["orders"]["ORD-001"]["status"] == "returned"
    assert result.database["payments"]["ORD-001"]["refunded_cents"] == 0


def test_refund_eligibility_is_read_only():
    result = graph.run_task(task("Am I eligible for a refund?", "ORD-006"))
    assert result.state["decision_state"].approved
    assert result.state["decision_state"].refund_cents == 1800
    assert "execution_result" not in result.state
    assert result.database["payments"]["ORD-006"]["refunded_cents"] == 0
    assert result.database["transactions"] == {}


def test_refund_writes_runtime_only_and_runs_are_independent():
    original_bytes = FIXTURE.read_bytes()
    baseline = load_fixture()
    request = task("Please process my refund", "ORD-006")
    first = graph.run_task(request, baseline=baseline)
    second = graph.run_task(request, baseline=baseline)

    assert first.state["execution_result"].refund_cents == 1800
    assert "$18.00 was issued" in first.state["final_response"]
    assert len(first.database["transactions"]) == 1
    assert first.database == second.database
    first.database["payments"]["ORD-006"]["refunded_cents"] = 5
    assert second.database["payments"]["ORD-006"]["refunded_cents"] == 1800
    assert baseline["payments"]["ORD-006"]["refunded_cents"] == 0
    assert FIXTURE.read_bytes() == original_bytes


@pytest.mark.parametrize(("query", "order", "reason"), [
    ("Cancel my order", "ORD-008", "awaiting shipment"),
    ("Return my item", "ORD-004", "outside the return window"),
    ("Return my item", "ORD-005", "non-returnable"),
    ("Issue a refund", "ORD-001", "return must be accepted"),
    ("Issue a refund", "ORD-007", "no refundable balance"),
])
def test_expected_policy_denials_do_not_execute(query, order, reason):
    result = graph.run_task(task(query, order))
    assert not result.state["decision_state"].approved
    assert reason in result.state["final_response"]
    assert "execution_result" not in result.state
    assert result.database == fresh_database()


@pytest.mark.parametrize(("order_id", "email", "expected"), [
    ("ORD-003", "maya@example.test", "denied"),
    ("ORD-001", "wrong@example.test", "denied"),
    ("ORD-999", "maya@example.test", "denied"),
    (None, "maya@example.test", "missing_details"),
])
def test_authorization_precedes_any_order_retrieval(order_id, email, expected):
    result = graph.run_task(task("What is my order status?", order_id, email=email))
    assert result.state["identity_state"].status == expected
    assert "order_state" not in result.state
    assert result.database == fresh_database()


def test_ambiguous_request_asks_for_clarification():
    result = graph.run_task(task("Cancel my order and issue a refund"))
    assert result.state["intent"] == "clarify"
    assert "identity_state" not in result.state
    assert result.database == fresh_database()


def test_action_is_idempotent_and_rejects_unapproved_arguments():
    db = fresh_database()
    request = task("Please process my refund", "ORD-006")
    decision = Decision(approved=True, reason="Eligible", action="refund", refund_cents=1800)
    wrong_amount = decision.model_copy(update={"refund_cents": 1799})
    assert apply_action(db, request, "process_refund", wrong_amount).status == "rejected"
    assert apply_action(db, request, "refund_eligibility", decision).status == "rejected"
    assert apply_action(db, request.model_copy(update={"email": "wrong@example.test"}), "process_refund", decision).status == "rejected"
    assert db == fresh_database()

    first = apply_action(db, request, "process_refund", decision)
    second = apply_action(db, request, "process_refund", decision)
    assert first.transaction_id == second.transaction_id
    assert second.replayed
    assert len(db["transactions"]) == 1
    assert db["payments"]["ORD-006"]["refunded_cents"] == 1800


def test_execution_error_is_traced_and_does_not_confirm_success(monkeypatch):
    def fail(*args):
        raise RuntimeError("simulated runtime failure")

    monkeypatch.setattr(nodes, "apply_action", fail)
    result = graph.run_task(task("Please process my refund", "ORD-006"))
    assert result.state["execution_result"].status == "failed"
    assert "couldn't confirm" in result.state["final_response"]
    assert result.database == fresh_database()
    assert any(event["executor"] == "apply_action" and event["status"] == "error" for event in result.events)


def test_response_checks_amount_even_if_execution_reports_success():
    response = graph.render_response(
        task("Issue a refund", "ORD-006"), "process_refund",
        Identity(status="authorized", customer_id="CUS-001", order_id="ORD-006"),
        decision=Decision(approved=True, reason="Eligible", action="refund", refund_cents=1800),
        execution=Execution(status="succeeded", action="refund", transaction_id="txn", refund_cents=1799),
    )
    assert "couldn't confirm" in response


def test_ollama_structured_output_contract_with_stubbed_http():
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert request.url.path == "/api/chat"
        properties = payload["format"]["properties"]
        content = {"intent": "process_refund"} if "intent" in properties else {"eligible": False}
        return httpx.Response(200, json={
            "model": payload["model"], "message": {"role": "assistant", "content": json.dumps(content)},
            "done": True,
        })

    transport = httpx.MockTransport(respond)
    supervisor = ChatOllama(model="qwen3:0.6b", client_kwargs={"transport": transport})
    decision = ChatOllama(model="llama3.1:8b", client_kwargs={"transport": transport})
    result = graph.run_task(
        task("Please process my refund", "ORD-006"), supervisor_model=supervisor, decision_model=decision,
    )

    assert [call["model"] for call in calls] == ["qwen3:0.6b", "llama3.1:8b"]
    assert result.state["intent"] == "process_refund"
    assert result.state["decision_state"].model_assessment.eligible is False
    assert not result.state["decision_state"].approved
    assert result.database == fresh_database()


def test_public_policy_bypasses_identity_and_payment():
    result = graph.run_task(Task(task_id="policy", query="What is your return policy?"))
    assert result.state["policy_state"]["return_window_days"] == 30
    assert "30 days" in result.state["final_response"]
    assert [item["component"] for item in result.state["agent_history"]] == [
        "supervisor", "policy", "response_generation",
    ]
    policy = result.state["agent_history"][1]
    assert policy["evidence_ids"] == [result.state["tool_history"][0]["event_id"]]
    assert result.database == fresh_database()


def test_decision_uses_observed_order_state_without_refetching(monkeypatch):
    retrieve = nodes.get_order_and_product

    def incorrect_delivery(*args, **kwargs):
        facts = retrieve(*args, **kwargs)
        facts["order"]["delivered_on"] = "2026-10-01"
        return facts

    monkeypatch.setattr(nodes, "get_order_and_product", incorrect_delivery)
    result = graph.run_task(task("Return my item"))
    assert result.state["order_state"]["order"]["delivered_on"] == "2026-10-01"
    assert result.state["decision_state"].reason == "The order is outside the return window."
    assert "payment_state" not in result.state
    assert "execution_result" not in result.state
    assert result.database == fresh_database()
    decision = next(item for item in result.state["agent_history"] if item["component"] == "decision")
    assert decision["state_sources"]["order_state"] == result.state["state_provenance"]["order_state"]


def test_action_rechecks_authoritative_data_when_upstream_state_approves(monkeypatch):
    retrieve = nodes.get_order_and_product

    def incorrect_status(*args, **kwargs):
        facts = retrieve(*args, **kwargs)
        facts["order"]["status"] = "placed"
        return facts

    monkeypatch.setattr(nodes, "get_order_and_product", incorrect_status)
    result = graph.run_task(task("Cancel my order", "ORD-008"))
    assert result.state["decision_state"].approved
    assert result.state["execution_result"].status == "rejected"
    assert "couldn't confirm" in result.state["final_response"]
    assert result.database == fresh_database()


def test_mutations_require_explicit_action_and_matching_order():
    for query, order_id in (
        ("How can I cancel my order?", "ORD-002"),
        ("Cancel my order ORD-008", "ORD-002"),
        ("Please cancel my order only if a refund is available", "ORD-002"),
    ):
        result = graph.run_task(task(query, order_id))
        assert "execution_result" not in result.state
        assert result.database == fresh_database()


def test_all_five_agents_can_use_structured_ollama_outputs():
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        fields = set(payload["format"]["properties"])
        content = {
            frozenset({"intent"}): {"intent": "process_refund"},
            frozenset({"order_id", "email", "zip_code"}): {"email": "maya@example.test"},
            frozenset({"status"}): {"status": "returned"},
            frozenset({"topic"}): {"topic": "refunds"},
            frozenset({"eligible"}): {"eligible": True},
        }[frozenset(fields)]
        calls.append(payload["model"])
        return httpx.Response(200, json={
            "model": payload["model"],
            "message": {"role": "assistant", "content": json.dumps(content)},
            "done": True,
        })

    transport = httpx.MockTransport(respond)

    def model(tag):
        return ChatOllama(model=tag, client_kwargs={"transport": transport})

    result = graph.run_task(
        task("Please process my refund. My email is maya@example.test.", "ORD-006", email=None),
        supervisor_model=model("qwen3:4b"), specialist_model=model("qwen3:0.6b"),
        decision_model=model("llama3.1:8b"),
    )
    assert calls == ["qwen3:4b", "qwen3:0.6b", "qwen3:0.6b", "qwen3:0.6b", "llama3.1:8b"]
    assert result.state["execution_result"].refund_cents == 1800
    payment = next(item for item in result.state["agent_history"] if item["component"] == "payment_information")
    assert payment["component_type"] == "node"


def test_invalid_model_output_is_categorized_without_running_tools():
    class InvalidModel:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return {"intent": "unrecognized"}

    result = graph.run_task(task("Process my refund"), supervisor_model=InvalidModel())
    assert result.state["error_state"]["category"] == "invalid_model_output"
    assert result.state["agent_history"][0]["status"] == "failed"
    assert result.state.get("tool_history", []) == []
    assert result.database == fresh_database()


def test_invalid_studio_task_is_captured_before_node_execution():
    from matrace.tracing.collector import RunTrace
    from retail_mas.src.graphs import build_graph

    trace = RunTrace("schema-check", "")
    state = build_graph(fresh_database(), trace).invoke({"task": {"query": "Where is my order?"}})
    event = trace.events[0]
    assert state["error_state"]["invocation_id"] == event["event_id"]
    assert event["executor"] == "supervisor"
    assert event["status"] == "error" and event["stage"] == "input_validation"
    assert event["error_category"] == "invalid_input"
    assert "task_id" in event["error_message"]
    assert event["inputs"]["task"]["query"] == "Where is my order?"
    assert state["final_response"]


def test_invalid_node_output_is_captured_with_available_output(monkeypatch):
    monkeypatch.setattr(nodes, "identity_verification", lambda *args, **kwargs: {
        "identity_state": {"status": "unknown"},
    })
    result = graph.run_task(task("What is my order status?"))
    event = next(event for event in result.events if event["executor"] == "identity_verification")
    assert event["error_category"] == "invalid_output"
    assert event["stage"] == "output_validation" and event["duration_ms"] >= 0
    assert event["output"] == {"identity_state": {"status": "unknown"}}
    assert result.state["error_state"]["invocation_id"] == event["event_id"]
    assert "retry" in result.state["final_response"] or "try again" in result.state["final_response"]
