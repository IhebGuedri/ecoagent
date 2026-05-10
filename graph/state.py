from typing import Annotated, Sequence, TypedDict
import operator
from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    # Full conversation + tool results
    messages: Annotated[Sequence[BaseMessage], operator.add]

    # Which agent should act next
    next: str

    # The structured plan produced by Planner
    plan: list[dict]

    # Index of the current step being executed
    current_step: int

    # Final summary from Reviewer when task_done is called
    final_output: str | None

    # Original user request (preserved for context)
    user_request: str

    # Working directory for all file operations
    working_dir: str

    # Number of consecutive executor retries due to tool errors
    retry_count: int

    # Last tool error captured by the error handler
    last_error: str | None

    # Feedback from step validator to guide replanning
    step_feedback: str | None

    # Number of replans requested by the reviewer
    replan_count: int

    # Parallel execution: indices selected for fan-out
    parallel_steps: list[int]

    # Parallel execution: indices completed
    parallel_done: Annotated[list[int], operator.add]

    # Parallel execution: completion flag
    parallel_completed: bool

    # Parallel execution: per-task step index
    parallel_step_index: int | None

    # Tracing metadata
    provider: str
    model: str
    tracing_enabled: bool
