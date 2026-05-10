"""
Error handler: retries executor steps on tool errors with exponential backoff.
"""
import time
from langchain_core.messages import AIMessage
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata


@traceable(name="error_handler", run_type="chain")
def error_handler_node(state: AgentState) -> dict:
    apply_trace_metadata(state, "error_handler", step_index=state.get("current_step"))
    last_error = state.get("last_error")
    retry_count = state.get("retry_count", 0)

    if not last_error:
        if retry_count != 0:
            return {"retry_count": 0}
        return {}

    if retry_count >= 3:
        summary = f"Executor failed after {retry_count} retries: {last_error}"
        return {
            "messages": [AIMessage(content=summary)],
            "next": "reviewer",
            "last_error": last_error,
        }

    delay_seconds = 2 ** retry_count
    time.sleep(delay_seconds)

    note = f"Retrying executor after error (attempt {retry_count + 1}/3)."
    return {
        "messages": [AIMessage(content=note)],
        "retry_count": retry_count + 1,
        "last_error": None,
        "next": "executor",
    }
