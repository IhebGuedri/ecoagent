"""
Parallel join: waits for all fan-out steps to finish and advances the cursor.
"""
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata


@traceable(name="parallel_join", run_type="chain")
def parallel_join_node(state: AgentState) -> dict:
    apply_trace_metadata(state, "parallel_join", step_index=state.get("current_step"))
    parallel_steps = state.get("parallel_steps", [])
    parallel_done = state.get("parallel_done", [])
    if not parallel_steps:
        return {}

    if state.get("parallel_completed"):
        return {}

    if not set(parallel_steps).issubset(set(parallel_done)):
        return {}

    next_step = max(parallel_steps) + 1
    return {
        "current_step": next_step,
        "parallel_steps": [],
        "parallel_done": [],
        "parallel_completed": True,
        "next": "executor",
    }
