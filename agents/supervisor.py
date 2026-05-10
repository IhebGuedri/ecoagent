"""
Supervisor: pure routing node.
"""
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata


@traceable(name="supervisor", run_type="chain")
def supervisor_node(state: AgentState) -> dict:
    """Store the next node name in state for routing."""
    apply_trace_metadata(state, "supervisor", step_index=state.get("current_step"))
    return {"next": state.get("next", "planner")}


def supervisor_route(state: AgentState) -> str:
    """Return the name of the next node to execute."""
    return state.get("next", "planner")
