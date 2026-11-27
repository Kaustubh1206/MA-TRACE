# MA-TRACE

Phase 1 is a simulated retail support workflow for the MA-TRACE capstone. It handles order status, cancellation, return acceptance, refund eligibility, and refund processing.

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

The expected response is `Order ORD-006 is eligible for a refund of $18.00.` An explicit request such as `Please process my refund` runs the refund action. The order ID, email, and ZIP code are separate request inputs. All example data are synthetic. With no model flags, the Supervisor uses a limited keyword classifier and the Decision Agent uses the deterministic policy. These settings let you isolate workflow errors from model errors.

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
  --model qwen3:4b --decision-model llama3.1:8b \
  --trace data/traces/refund-with-models.jsonl
```

Choose the two tags independently. Set `--ollama-url` if your server uses a different address. The Supervisor returns a typed intent and the Decision Agent can use a model to assess eligibility. A model can make an eligibility assessment that disagrees with policy. The workflow records that assessment, requires policy approval for successful actions, and derives all amounts in Python. Starting with `qwen3:0.6b` requires the smallest of the three downloads.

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

The response should confirm an **$18.00** refund. Inspect the executed nodes and their state in Studio. Start a new thread for each independent trial so Studio starts with empty graph state. The retail fixture is copied into memory for each run.

To save runs in LangSmith, copy `.env.example` to `.env` if needed. Uncomment `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=ma-trace`, and `LANGSMITH_API_KEY`, then fill in your LangSmith key locally. Restart `langgraph dev` and run the example again. In LangSmith, open **Tracing → ma-trace** to inspect node inputs, outputs, latency, and any Ollama calls. Use synthetic data in traced runs because trace payloads can include request fields such as email and ZIP code. For terminal runs outside Studio, first load the same settings with `source .env`.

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
| `retail_mas/tools/` | Identity checks, lookups, policy rules, and transaction execution |
| `retail_mas/database/` and `data/database/` | Fixture loader, runtime copies, and synthetic records |
| `matrace/tracing/` | Raw event fields and JSONL collection |
| `tests/` | Workflow, transaction, and model adapter checks |

## Workflow and state

| Component | Input | Output |
| --- | --- | --- |
| Supervisor | Request text | Intent or clarification |
| Identity Verification | Order ID, email, ZIP | Verified customer and order IDs, or denial |
| Order and Product | Verified order ID | Order and product facts |
| Policy | Fixture policy | Versioned rules |
| Payment Information | Verified order ID | Paid and refunded balances |
| Decision | Order, product, policy, payment, intent, evaluation date | Approval, reason, action, amount, optional model assessment |
| Action Execution | Approved decision and request | Result, ledger ID, refund amount, and changed records |
| Response Generation | Intent and available decision or verified execution result | Customer-facing text |

The identity, order, policy, and payment agents call deterministic tools. The graph short-circuits on clarification and verification failure. An order status inquiry ends after order retrieval. A read-only refund check and a policy denial both bypass Action Execution.

`data/database/retail.json` contains a small hand-authored fixture. Each order contains one product and one payment record. Each task starts from a deep copy with an empty transaction ledger and uses a fixed default evaluation date of November 27, 2026. A placed order can be canceled and its remaining balance refunded together. A delivered order can be returned within 30 days inclusive, subject to product and category restrictions. Return acceptance changes the order to `returned`. A separate refund request can then refund the remaining balance. Already-returned fixture orders let you exercise this in independent runs. All money uses integer USD cents. The action tool checks authorization, eligibility, action, and amount against runtime data. Repeating the same authorized action inside a run reuses the ledger result.

Optional local JSONL logging records node and tool inputs and outputs, parent invocation IDs, state field producers, routing decisions, duration, and runtime record changes. Use a different trace path for each run. The traces include the synthetic request text. Phase 1 supplies the retail workflow and raw observations. The independent evaluation dataset, controlled fault injection, Transition Unit builder, dependency graph, and diagnosis pipeline are subsequent phases.
