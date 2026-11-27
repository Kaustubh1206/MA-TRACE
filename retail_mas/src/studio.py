"""Build an isolated retail graph for each LangGraph Studio run."""

import asyncio
import os
from uuid import uuid4

from matrace.tracing.collector import RunTrace
from retail_mas.database import fresh_database
from retail_mas.src.graphs import build_graph
from retail_mas.src.models import make_model


def _create_graph():
    url = os.getenv("MA_TRACE_OLLAMA_URL", "http://127.0.0.1:11434")
    trace = RunTrace(uuid4().hex, task_id="")
    return build_graph(
        fresh_database(),
        trace,
        supervisor_model=make_model(os.getenv("MA_TRACE_SUPERVISOR_MODEL"), url),
        specialist_model=make_model(os.getenv("MA_TRACE_SPECIALIST_MODEL"), url),
        decision_model=make_model(os.getenv("MA_TRACE_DECISION_MODEL"), url),
        interactive=True,
        max_clarification_attempts=int(os.getenv("MA_TRACE_MAX_CLARIFICATION_ATTEMPTS", "2")),
    )


async def make_studio_graph():
    # Fixture reads and chat client setup are synchronous.
    return await asyncio.to_thread(_create_graph)
