"""
Parallel executor: runs a specific step index without advancing the global cursor.
"""
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, trim_messages
from langchain_core.language_models import BaseChatModel
from langgraph.prebuilt import create_react_agent
from graph.state import AgentState
from tools import ALL_TOOLS
from langsmith import traceable
from tracing_utils import apply_trace_metadata, build_llm_config

EXECUTOR_SYSTEM = """
You are an expert software engineer. You execute tasks precisely using the tools provided.
Always verify your work. Use read_file to confirm writes. Use run_command to validate builds.
Working directory: {working_dir}
Current step: {step_desc}
"""


def make_parallel_executor_node(llm: BaseChatModel):
    executor_llm = llm.bind_tools(ALL_TOOLS)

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

    @traceable(name="parallel_executor", run_type="chain")
    def parallel_executor_node(state: AgentState) -> dict:
        plan = state.get("plan", [])
        step_idx = state.get("parallel_step_index")
        if step_idx is None or step_idx >= len(plan):
            return {"parallel_done": []}

        apply_trace_metadata(state, "parallel_executor", step_index=step_idx)

        step = plan[step_idx]
        step_desc = f"Step {step.get('step', step_idx + 1)}: {step.get('description', '')}"

        system = EXECUTOR_SYSTEM.format(
            working_dir=state.get("working_dir", "."),
            step_desc=step_desc,
        )

        try:
            react_agent = create_react_agent(executor_llm, ALL_TOOLS)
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

            messages = [SystemMessage(content=system)]
            if summary_msg:
                messages.append(summary_msg)
            messages.extend(trimmed)
            messages.append(HumanMessage(content=step_desc))

            llm_config = build_llm_config(state, "parallel_executor", step_index=step_idx)
            if llm_config:
                result = react_agent.invoke({"messages": messages}, config=llm_config)
            else:
                result = react_agent.invoke({"messages": messages})

            last_msg = result["messages"][-1]
            content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
            if isinstance(content, list):
                content = " ".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )

            return {
                "messages": [AIMessage(content=content)],
                "parallel_done": [step_idx],
                "last_error": None,
                "parallel_step_index": None,
            }
        except Exception as exc:
            return {
                "messages": [AIMessage(content=f"Executor tool error: {exc}")],
                "parallel_done": [step_idx],
                "last_error": str(exc),
                "parallel_step_index": None,
            }

    return parallel_executor_node
