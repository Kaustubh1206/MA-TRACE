"""Run one synthetic support request from the command line."""

import argparse
import os
from datetime import date
from pathlib import Path

from .src.graphs import run_task
from .src.models import make_model
from .src.objects import Task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--order-id")
    parser.add_argument("--email")
    parser.add_argument("--zip-code")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 11, 27))
    parser.add_argument("--task-id", default="demo")
    parser.add_argument(
        "--model", default=os.getenv("MA_TRACE_SUPERVISOR_MODEL"), help="Ollama model for the Supervisor",
    )
    parser.add_argument(
        "--decision-model", default=os.getenv("MA_TRACE_DECISION_MODEL"), help="Ollama model for Decision",
    )
    parser.add_argument(
        "--specialist-model", default=os.getenv("MA_TRACE_SPECIALIST_MODEL"),
        help="Ollama model for Identity, Order, and Policy",
    )
    parser.add_argument("--ollama-url", default=os.getenv("MA_TRACE_OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--trace", type=Path, help="Write this execution to a local JSONL file")
    args = parser.parse_args()

    task = Task(
        task_id=args.task_id, query=args.query, as_of=args.as_of, order_id=args.order_id,
        email=args.email, zip_code=args.zip_code,
    )
    result = run_task(
        task,
        supervisor_model=make_model(args.model, args.ollama_url),
        specialist_model=make_model(args.specialist_model, args.ollama_url),
        decision_model=make_model(args.decision_model, args.ollama_url),
        trace_path=args.trace,
    )
    print(result.state["final_response"])


if __name__ == "__main__":
    main()
