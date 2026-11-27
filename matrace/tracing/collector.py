"""Small Phase 1 run log. Transition Units and graph building are later phases."""

import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from langgraph.errors import GraphInterrupt
from pydantic import BaseModel, ValidationError
from pydantic_core import to_jsonable_python

from .schemas import ExecutorType, TraceEvent


def json_value(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        result = {key: json_value(item) for key, item in value.items()}
        if isinstance(result.get("task"), dict):
            result["task"].pop("email", None)
            result["task"].pop("zip_code", None)
        return result
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    return to_jsonable_python(value, serialize_unknown=True)


def error_message(error):
    if isinstance(error, ValidationError):
        return "; ".join(
            f"{'.'.join(map(str, item['loc'])) or '<value>'}: {item['msg']}" for item in error.errors()
        )
    return str(error)


class RunTrace:
    def __init__(self, trace_id: str, task_id: str):
        self.trace_id = trace_id
        self.event_namespace = trace_id
        self.task_id = task_id
        self.events: list[TraceEvent] = []
        self.producers: dict[str, str] = {}
        self.parent: TraceEvent | None = None

    def observe(self, executor: str, executor_type: ExecutorType, inputs: dict, call, *, clarification=None):
        args = json_value(inputs)
        parent = self.parent
        event: TraceEvent = {
            "event_id": f"{self.event_namespace}:{len(self.events) + 1}",
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "sequence": len(self.events) + 1,
            "executor": executor,
            "executor_type": executor_type,
            "parent_event_id": parent["event_id"] if parent else None,
            "parent_executor": parent["executor"] if parent else None,
            "inputs": args,
            "state_sources": {key: self.producers.get(key) for key in inputs} if parent is None else {},
            "started_at": datetime.now(UTC).isoformat(),
            "stage": "execution",
        }
        if clarification:
            event["clarification"] = {**clarification, "phase": "resume"}
            event["event_id"] = f"{clarification['clarification_id']}:resume"
        self.events.append(event)
        self.parent = event
        start = perf_counter()
        try:
            output = call()
            event.update(status="completed", output=json_value(output))
            event.pop("stage", None)
            if executor_type in ("agent", "node"):
                for key in output:
                    self.producers[key] = event["event_id"]
            return output
        except GraphInterrupt:
            event["status"] = "interrupted"
            if clarification:
                event["clarification"]["phase"] = "interruption"
                event["event_id"] = f"{clarification['clarification_id']}:interruption"
            raise
        except Exception as error:
            event.update(status="error", error=type(error).__name__, error_message=error_message(error))
            if "output" not in event and event["stage"] == "execution":
                model_output = getattr(error, "llm_output", None)
                if model_output is not None:
                    event["output"] = json_value(model_output)
                elif isinstance(error, ValidationError):
                    event["output"] = json_value({"invalid_fields": error.errors(include_url=False)})
            if executor_type == "tool":
                event["error_category"] = "tool_error"
            raise
        finally:
            event["duration_ms"] = round((perf_counter() - start) * 1000, 3)
            self.parent = parent

    def write(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            for event in self.events:
                stream.write(json.dumps(event) + "\n")
