"""Run one synthetic support request from the command line."""

import argparse
from datetime import date
from pathlib import Path

from langchain_ollama import ChatOllama

from .graph import run_task
from .schemas import Task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--order-id")
    parser.add_argument("--email")
    parser.add_argument("--zip-code")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 11, 27))
    parser.add_argument("--task-id", default="demo")
    parser.add_argument("--model", help="Ollama model for the Supervisor; omit for offline routing")
    parser.add_argument("--decision-model", help="Ollama model for Decision; omit for deterministic policy")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--trace", type=Path, help="Write this execution to a local JSONL file")
    args = parser.parse_args()

    def make_model(tag):
        return ChatOllama(model=tag, base_url=args.ollama_url, temperature=0, reasoning=False) if tag else None

    task = Task(
        task_id=args.task_id, query=args.query, as_of=args.as_of, order_id=args.order_id,
        email=args.email, zip_code=args.zip_code,
    )
    result = run_task(
        task, supervisor_model=make_model(args.model), decision_model=make_model(args.decision_model),
        trace_path=args.trace,
    )
    print(result.state["final_response"])


if __name__ == "__main__":
    main()
