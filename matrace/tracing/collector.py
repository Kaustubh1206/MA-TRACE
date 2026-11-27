"""Small Phase 1 run log. Transition Units and graph building are later phases."""

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel

from .schemas import ExecutorType, TraceEvent


def json_value(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    return deepcopy(value)


class RunTrace:
    def __init__(self, trace_id: str, task_id: str):
        self.trace_id = trace_id
        self.task_id = task_id
        self.events: list[TraceEvent] = []
        self.producers: dict[str, str] = {}
        self.parent: TraceEvent | None = None

    def observe(self, executor: str, executor_type: ExecutorType, inputs: dict, call):
        args = json_value(inputs)
        if isinstance(args.get("task"), dict):
            args["task"].pop("email", None)
            args["task"].pop("zip_code", None)
        parent = self.parent
        event: TraceEvent = {
            "event_id": f"{self.trace_id}:{len(self.events) + 1}",
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "sequence": len(self.events) + 1,
            "executor": executor,
            "executor_type": executor_type,
            "parent_event_id": parent["event_id"] if parent else None,
            "parent_executor": parent["executor"] if parent else None,
            "inputs": args,
            "state_sources": {key: self.producers.get(key) for key in inputs} if parent is None else {},
        }
        self.events.append(event)
        self.parent = event
        start = perf_counter()
        try:
            output = call()
            event.update(status="completed", output=json_value(output))
            if executor_type in ("agent", "node"):
                for key in output:
                    self.producers[key] = event["event_id"]
            return output
        except Exception as error:
            event.update(status="error", error=type(error).__name__)
            raise
        finally:
            event["duration_ms"] = round((perf_counter() - start) * 1000, 3)
            self.parent = parent

    def write(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for event in self.events:
                stream.write(json.dumps(event) + "\n")
