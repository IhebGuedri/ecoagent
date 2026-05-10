from langchain_core.tools import tool


@tool
def task_done(summary: str) -> str:
    """
    Signal that the task is fully complete.
    Call this ONLY when all steps are done and validated.
    Args:
        summary: human-readable summary of what was accomplished
    """
    return f"TASK_DONE::{summary}"
