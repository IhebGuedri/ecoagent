"""
Parallel router: selects independent read-only steps for fan-out.
"""
from langgraph.types import Send
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata

READ_ONLY_ACTIONS = {"read_file", "list_files", "search_files"}


@traceable(name="parallel_router", run_type="chain")
def parallel_router_node(state: AgentState) -> dict:
    apply_trace_metadata(state, "parallel_router", step_index=state.get("current_step"))
    plan = state.get("plan", [])
    step_idx = state.get("current_step", 0)

    if step_idx >= len(plan):
        return {
            "parallel_steps": [],
            "parallel_done": [],
            "parallel_completed": False,
            "next": "reviewer",
        }

    parallel_steps: list[int] = []
    for idx in range(step_idx, len(plan)):
        step = plan[idx]
        action = step.get("action")
        depends_on = step.get("depends_on") or []
        if action not in READ_ONLY_ACTIONS or depends_on:
            break
        parallel_steps.append(idx)

    if len(parallel_steps) < 2:
        return {
            "parallel_steps": [],
            "parallel_done": [],
            "parallel_completed": False,
        }

    return {
        "parallel_steps": parallel_steps,
        "parallel_done": [],
        "parallel_completed": False,
    }


def parallel_route(state: AgentState):
    plan = state.get("plan", [])
    step_idx = state.get("current_step", 0)
    if step_idx >= len(plan):
        return "reviewer"

    parallel_steps = state.get("parallel_steps", [])
    if len(parallel_steps) >= 2 and not state.get("parallel_completed"):
        return [
            Send("parallel_executor", {"parallel_step_index": idx})
            for idx in parallel_steps
        ]

    return "executor"
