"""Fields captured for one raw execution event."""

from typing import Literal, NotRequired, TypedDict

ExecutorType = Literal["agent", "node", "tool", "router"]


class TraceEvent(TypedDict):
    event_id: str
    trace_id: str
    task_id: str
    sequence: int
    executor: str
    executor_type: ExecutorType
    parent_event_id: str | None
    parent_executor: str | None
    inputs: dict
    state_sources: dict[str, str | None]
    started_at: str
    status: NotRequired[Literal["completed", "error", "interrupted"]]
    output: NotRequired[object]
    error: NotRequired[str]
    duration_ms: NotRequired[float]
