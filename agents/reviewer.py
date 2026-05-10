"""
Reviewer: validates executor output. Calls task_done or loops back.
"""
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, trim_messages
from langchain_core.language_models import BaseChatModel
from graph.state import AgentState
from langsmith import traceable
from tracing_utils import apply_trace_metadata, build_llm_config

REVIEWER_SYSTEM = """
You are a code reviewer. Look at the work done so far and decide:
1. If the task is fully complete -> call task_done with a summary.
2. If there are errors or missing steps -> reply with what still needs to be done.
Be concise and definitive.
"""

MAX_REPLANS = 3


def make_reviewer_node(llm: BaseChatModel):
    from tools import task_done as task_done_tool

    reviewer_llm = llm.bind_tools([task_done_tool])

    def summarize_history(messages: list) -> HumanMessage:
        lines = []
        used = 0
        for msg in messages:
            role = getattr(msg, "type", msg.__class__.__name__)
            content = msg.content if hasattr(msg, "content") else str(msg)
            if isinstance(content, list):
                content = " ".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            text = " ".join(str(content).split())
            if not text:
                continue
            line = f"{role}: {text}"
            lines.append(line)
            used += len(line)
            if used >= 1200:
                break

        summary = "Context summary:\n" + "\n".join(lines)
        return HumanMessage(content=summary)

    @traceable(name="reviewer", run_type="chain")
    def reviewer_node(state: AgentState) -> dict:
        apply_trace_metadata(state, "reviewer", step_index=state.get("current_step"))
        history = list(state.get("messages", []))
        trimmed = trim_messages(
            history,
            max_tokens=20,
            token_counter=len,
            strategy="last",
            start_on="human",
        )
        summary_msg = None
        if len(trimmed) < len(history):
            summary_msg = summarize_history(history[: len(history) - len(trimmed)])

        messages = [SystemMessage(content=REVIEWER_SYSTEM)]
        if summary_msg:
            messages.append(summary_msg)
        messages.extend(trimmed)

        llm_config = build_llm_config(state, "reviewer", step_index=state.get("current_step"))
        response = (
            reviewer_llm.invoke(messages, config=llm_config)
            if llm_config
            else reviewer_llm.invoke(messages)
        )

        # Check if task_done was called
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "task_done":
                    summary = tc["args"].get("summary", "Task complete.")
                    return {
                        "messages": [response],
                        "final_output": summary,
                        "next": "END",
                    }

        # task_done not called -> send back to planner for more steps
        replan_count = int(state.get("replan_count", 0)) + 1
        if replan_count > MAX_REPLANS:
            summary = (
                "Stopping after repeated replans without task completion. "
                "Please refine the task or provide more constraints."
            )
            return {
                "messages": [response, AIMessage(content=summary)],
                "final_output": summary,
                "replan_count": replan_count,
                "next": "END",
            }

        return {
            "messages": [response],
            "replan_count": replan_count,
            "next": "planner",
        }

    return reviewer_node
