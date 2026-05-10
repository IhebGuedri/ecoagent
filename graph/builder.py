from langgraph.graph import StateGraph, END
from langchain_core.language_models import BaseChatModel
from graph.state import AgentState
from agents.planner import planner_node
from agents.executor import make_executor_node
from agents.parallel_executor import make_parallel_executor_node
from agents.reviewer import make_reviewer_node
from agents.supervisor import supervisor_node, supervisor_route
from agents.error_handler import error_handler_node
from agents.step_validator import make_step_validator_node
from agents.parallel_router import parallel_router_node, parallel_route
from agents.parallel_join import parallel_join_node


def build_graph(llm: BaseChatModel, checkpointer=None):
    graph = StateGraph(AgentState)

    # Partial-apply the LLM into each node
    executor = make_executor_node(llm)
    parallel_executor = make_parallel_executor_node(llm)
    reviewer = make_reviewer_node(llm)
    step_validator = make_step_validator_node(llm)

    # Register nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("planner", lambda s: planner_node(s, llm))
    graph.add_node("parallel_router", parallel_router_node)
    graph.add_node("executor", executor)
    graph.add_node("parallel_executor", parallel_executor)
    graph.add_node("error_handler", error_handler_node)
    graph.add_node("step_validator", step_validator)
    graph.add_node("parallel_join", parallel_join_node)
    graph.add_node("reviewer", reviewer)

    # Entry point
    graph.set_entry_point("supervisor")

    # Supervisor conditionally routes based on state["next"]
    graph.add_conditional_edges(
        "supervisor",
        supervisor_route,
        {
            "planner": "planner",
            "parallel_router": "parallel_router",
            "executor": "executor",
            "reviewer": "reviewer",
            "END": END,
        },
    )

    graph.add_conditional_edges(
        "parallel_router",
        parallel_route,
        {
            "executor": "executor",
            "reviewer": "reviewer",
            "parallel_executor": "parallel_executor",
        },
    )

    # Each agent sends control back to supervisor
    graph.add_edge("planner", "supervisor")
    graph.add_edge("executor", "error_handler")
    graph.add_edge("error_handler", "step_validator")
    graph.add_edge("step_validator", "supervisor")
    graph.add_edge("parallel_executor", "parallel_join")
    graph.add_edge("parallel_join", "supervisor")
    graph.add_edge("reviewer", "supervisor")

    return graph.compile(checkpointer=checkpointer)
