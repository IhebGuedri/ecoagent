"""
Planner: receives the user request, produces a JSON step plan.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.language_models import BaseChatModel
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata, build_llm_config

PLANNER_SYSTEM = """
You are a senior software architect and task planner.
Given a coding task, break it down into clear, sequential steps.
Return ONLY a JSON array of steps, each step being an object like:
    { "step": 1, "action": "read_file", "description": "Read main.py to understand structure" }

You may optionally include a depends_on list of step numbers, e.g.:
    { "step": 3, "action": "write_file", "description": "...", "depends_on": [1, 2] }

Available actions: read_file, write_file, list_files, search_files, run_command,
                   delete_file, rename_file, task_done.
Be concrete, specific, and order-aware.
"""


@traceable(name="planner", run_type="chain")
def planner_node(state: AgentState, llm: BaseChatModel) -> dict:
    apply_trace_metadata(state, "planner", step_index=state.get("current_step"))
    feedback = state.get("step_feedback")
    feedback_block = f"\n\nStep feedback: {feedback}" if feedback else ""
    messages = [
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(
            content=(
                f"Task: {state['user_request']}"
                f"{feedback_block}\n\nProduce the step plan."
            )
        ),
    ]
    llm_config = build_llm_config(state, "planner", step_index=state.get("current_step"))
    response = llm.invoke(messages, config=llm_config) if llm_config else llm.invoke(messages)
    raw = response.content.strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        plan = json.loads(raw)
    except json.JSONDecodeError:
        plan = [{"step": 1, "action": "run_command", "description": raw}]

    return {
        "messages": [AIMessage(content=f"Plan created: {len(plan)} steps.")],
        "plan": plan,
        "current_step": 0,
        "next": "parallel_router",
    }
