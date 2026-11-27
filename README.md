# MA-TRACE

Phase 1 is a simulated retail support workflow for the MA-TRACE capstone. It handles order status, public policy questions, cancellation, return acceptance, refund eligibility, and refund processing.

## Set up with uv

From the repository root, with [uv installed](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
uv run --locked pytest
```

The project uses Python 3.12. uv supplies a repository-local `.venv`.

## Run a task

```sh
uv run --locked python main.py "Am I eligible for a refund?" \
  --order-id ORD-006 --email maya@example.test --zip-code 10038 \
  --trace data/traces/refund-check.jsonl
```

The expected response is `Order ORD-006 is eligible for a refund of $18.00.` An explicit request such as `Please process my refund` runs the refund action. The order ID, email, and ZIP code can be supplied as request fields. All example data are synthetic. With no model settings, the five agents use deterministic fallbacks so you can check workflow behavior independently of model behavior.

### Run with local Ollama models

Install [Ollama](https://ollama.com/download) and start it with `ollama serve` if its service is stopped. Pull the tags you intend to use:

```sh
ollama pull llama3.1:8b
ollama pull qwen3:4b
ollama pull qwen3:0.6b
```

```sh
uv run --locked python main.py "Please process my refund" \
  --order-id ORD-006 --email maya@example.test --zip-code 10038 \
  --model qwen3:4b --specialist-model qwen3:0.6b --decision-model llama3.1:8b \
  --trace data/traces/refund-with-models.jsonl
```

Choose the Supervisor, specialist, and Decision tags independently. Identity, Order, and Policy share the specialist model configuration and make separate structured calls. Set `--ollama-url` if your server uses a different address. The Decision Agent evaluates the supplied state and records its model assessment. Python derives monetary amounts and validates writes.

For reusable local settings, copy `.env.example` to `.env`, edit it, and run `source .env` in your shell. CLI flags override those settings. Both `python main.py` and `python -m retail_mas` accept the same arguments.

## Visualize with LangGraph Studio and monitor with LangSmith

From the repository root, run:

```sh
uv sync --locked
uv run --locked langgraph dev
```

Open the **Studio UI** URL printed by the terminal. Select the `retail` graph, create a new thread, and run this input in JSON mode:

```json
{
  "task": {
    "task_id": "studio-demo",
    "query": "Please process my refund",
    "order_id": "ORD-006",
    "email": "maya@example.test",
    "zip_code": "10038"
  }
}
```

The response should confirm an **$18.00** refund. Inspect `decision_state`, `execution_result`, `agent_history`, and `tool_history` in Studio. Start a new thread for each independent trial so Studio starts with empty graph state. The retail fixture is copied into memory for each run.

Try `{"task":{"task_id":"policy-demo","query":"What is your return policy?"}}` to see Supervisor → Policy → Response without identity or payment retrieval. To exercise clarification, start a new thread with `{"task":{"task_id":"clarify-demo","query":"Please cancel my order"}}`. When execution pauses, resume that thread with `{"order_id":"ORD-002","email":"maya@example.test","zip_code":"10038"}`. The workflow should continue the original cancellation and refund **$36.00**.

To test two clarification attempts in one run, start with `{"task":{"task_id":"clarify-two-steps","query":"Please cancel my order","email":"maya@example.test"}}`. Resume the first interruption with `{"order_id":"ORD-002"}` and the second with `{"zip_code":"10038"}`. The first pause resumes Supervisor with the original intent. The second resumes Identity, which can verify the explicit fields directly. The cancellation should still refund **$36.00**. In the final state, `clarification_attempts` should be `2`, and `clarification_history` should group each request, interruption, and resume by its clarification ID. Set `MA_TRACE_MAX_CLARIFICATION_ATTEMPTS` in `.env` to override the default of two.

An explicit request supplies transaction consent under the default fixture rules. To exercise a policy that requires a separate confirmation, use a test fixture with `policies.confirmation_required` set to a topic map such as `{"cancellations":true}`. The confirmation is bound to the order ID, action, and amount.

To save runs in LangSmith, copy `.env.example` to `.env` if needed. Uncomment `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=ma-trace`, and `LANGSMITH_API_KEY`, then fill in your LangSmith key locally. Restart `langgraph dev` and run the example again. In LangSmith, open **Tracing → ma-trace** to inspect node inputs, outputs, latency, and any Ollama calls. Use synthetic data in traced runs because trace payloads can include request fields such as email and ZIP code. For terminal runs outside Studio, first load the same settings with `source .env`.

To see all five model calls on a transaction trace, also enable the three `MA_TRACE_*_MODEL` settings in `.env` and make sure the corresponding Ollama models are running.

## Where to read the code

| Path | Purpose |
| --- | --- |
| `main.py` | Command-line entry point |
| `retail_mas/src/graphs.py` | LangGraph wiring and isolated task runs |
| `retail_mas/src/nodes.py` and `retail_mas/src/routing.py` | State updates and branch decisions |
| `retail_mas/src/state.py` and `retail_mas/src/objects.py` | Shared state and validated request and result types |
| `retail_mas/src/models.py` and `retail_mas/src/prompts.py` | Ollama model setup and model instructions |
| `langgraph.json` and `retail_mas/src/studio.py` | Local Studio configuration and graph factory |
| `retail_mas/agents/` | Supervisor and Decision logic |
| `retail_mas/src/tools.py` and `retail_mas/src/retail_rules.py` | Deterministic lookups, policy rules, and guarded transaction execution |
| `retail_mas/database/` and `data/database/` | Fixture loader, runtime copies, and synthetic records |
| `matrace/tracing/` | Raw event fields and JSONL collection |
| `tests/` | Workflow, transaction, and model adapter checks |

## Workflow and state

| Component | Input | Output |
| --- | --- | --- |
| Supervisor | Request text | Intent or clarification |
| Identity Agent | Customer text and supplied order ID, email, ZIP | `identity_state` from deterministic verification |
| Order Agent | Authorized order | Interpreted `order_state` |
| Policy Agent | Request topic or intent | Versioned, structured `policy_state` |
| Payment Information Node | Verified order ID | `payment_state` with paid and refunded balances |
| Decision Agent | Observed order, policy, and payment state when needed | `decision_state` with eligibility, proposed action, and amount |
| Action Execution Node | Approved decision and authorized explicit request | `execution_result` with ledger ID and changed records |
| Response Generation Node | Applicable policy, order facts, decision, or verified execution | `final_response` |

Public policy inquiries bypass identity. Order status stops after order retrieval. Returns bypass payment retrieval because return acceptance does not issue a refund. Cancellation consults payment for the remaining balance. Refund checks, policy denials, and unauthorized requests bypass Action Execution.

Decision uses the exact upstream values in shared state, so a wrong delivery date can affect eligibility. Action Execution independently checks authorization, explicit intent, and current transaction parameters before writing. Agent and tool history records carry evidence IDs and state producer IDs for later MA-TRACE dependency analysis.

`data/database/retail.json` contains a small hand-authored fixture. Each order contains one product and one payment record. Each task starts from a deep copy with an empty transaction ledger and uses a fixed default evaluation date of November 27, 2026. A placed order can be canceled and its remaining balance refunded together. A delivered order can be returned within 30 days inclusive, subject to product and category restrictions. Return acceptance changes the order to `returned`. A separate refund request can then refund the remaining balance. Already-returned fixture orders let you exercise this in independent runs. All money uses integer USD cents. The action tool checks authorization, eligibility, action, and amount against runtime data. Repeating the same authorized action inside a run reuses the ledger result.

Optional local JSONL logging records node and tool inputs and outputs, parent invocation IDs, state field producers, routing decisions, duration, and runtime record changes. Use a different trace path for each run. The traces include the synthetic request text. Phase 1 supplies the retail workflow and raw observations. The independent evaluation dataset, controlled fault injection, Transition Unit builder, dependency graph, and diagnosis pipeline are subsequent phases.
