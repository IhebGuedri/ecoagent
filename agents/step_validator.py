"""
Step validator: checks executor output for failure signals or replan needs.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.language_models import BaseChatModel
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata, build_llm_config

STEP_VALIDATOR_SYSTEM = """
You are a step validator for a coding agent.
Decide whether the last executor result indicates failure or changes the next steps.
Return ONLY JSON:
{"should_replan": true|false, "feedback": "short reason or new info"}
"""


def make_step_validator_node(llm: BaseChatModel):
    @traceable(name="step_validator", run_type="chain")
    def step_validator_node(state: AgentState) -> dict:
        apply_trace_metadata(state, "step_validator", step_index=state.get("current_step"))
        messages = list(state.get("messages", []))
        last_msg = messages[-1] if messages else None
        last_content = last_msg.content if last_msg and hasattr(last_msg, "content") else ""

        if isinstance(last_content, list):
            last_content = " ".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in last_content
            )

        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])
        current_step = plan[step_idx - 1] if step_idx > 0 and step_idx <= len(plan) else {}

        user_msg = (
            f"Last executor output:\n{last_content}\n\n"
            f"Current step: {current_step}\n"
            f"Next step index: {step_idx}\n"
            f"Plan length: {len(plan)}"
        )

        llm_config = build_llm_config(state, "step_validator", step_index=state.get("current_step"))
        prompt_messages = [
            SystemMessage(content=STEP_VALIDATOR_SYSTEM),
            HumanMessage(content=user_msg),
        ]
        response = (
            llm.invoke(prompt_messages, config=llm_config)
            if llm_config
            else llm.invoke(prompt_messages)
        )

        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"should_replan": False, "feedback": ""}

        should_replan = bool(parsed.get("should_replan"))
        feedback = str(parsed.get("feedback", "")).strip()

        if should_replan:
            note = feedback or "Replan requested by step validator."
            return {
                "messages": [AIMessage(content=f"StepValidator: {note}")],
                "step_feedback": note,
                "next": "planner",
            }

        return {
            "step_feedback": None,
        }

    return step_validator_node
