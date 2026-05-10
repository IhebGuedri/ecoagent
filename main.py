#!/usr/bin/env python3
"""
Code AI Agent - CLI

Usage:
    python main.py \
        --provider anthropic \
        --model claude-sonnet-4-20250514 \
        --api-key sk-ant-... \
        --task "Add error handling to all async functions in src/" \
        --dir ./my-project
"""
# Load .env before any other imports that read environment variables.
from dotenv import load_dotenv
import os

_here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_here, ".env"))
load_dotenv()

import argparse
import json
import sqlite3
import uuid
from rich.console import Console
from rich.panel import Panel
from providers.model_factory import build_model
from graph.builder import build_graph
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from langsmith.run_helpers import trace

console = Console()


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _save_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_agent(
    provider: str,
    model: str,
    api_key: str,
    task: str | None,
    working_dir: str,
    resume: bool = False,
    no_tracing: bool = False,
) -> None:
    original_cwd = os.getcwd()

    agent_dir = os.path.join(working_dir, ".agent")
    os.makedirs(agent_dir, exist_ok=True)
    checkpoint_path = os.path.join(agent_dir, "checkpoints.db")
    last_run_path = os.path.join(agent_dir, "last_run.json")
    last_interrupt_path = os.path.join(agent_dir, "last_interrupt.json")

    run_input = None
    tracing_enabled = not no_tracing
    if tracing_enabled:
        _has_key = any(
            os.environ.get(f"{prefix}_API_KEY", "").strip()
            for prefix in ["LANGGRAPH", "LANGSMITH", "LANGCHAIN"]
        )
        if not _has_key:
            tracing_enabled = False
            console.print("[yellow]LangSmith key not found - tracing disabled.[/yellow]")
        else:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ.setdefault("LANGCHAIN_PROJECT", "code-agent")
    else:
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
    if resume:
        last_run = _load_json(last_run_path)
        if last_run and last_run.get("working_dir"):
            working_dir = last_run["working_dir"]
            agent_dir = os.path.join(working_dir, ".agent")
            checkpoint_path = os.path.join(agent_dir, "checkpoints.db")
            last_run_path = os.path.join(agent_dir, "last_run.json")
            last_interrupt_path = os.path.join(agent_dir, "last_interrupt.json")

        last_run = _load_json(last_run_path)
        last_interrupt = _load_json(last_interrupt_path)
        if not last_run or not last_interrupt:
            console.print("No interrupted run to resume.")
            return
        task = last_run.get("task")
        thread_id = last_run.get("thread_id")
        prompt = last_interrupt.get("prompt", "Confirm? [y/n]")
    else:
        thread_id = str(uuid.uuid4())
        prompt = None

    os.makedirs(agent_dir, exist_ok=True)

    if not os.path.isdir(working_dir):
        raise ValueError(f"Working directory not found: {working_dir}")

    console.print(
        Panel(
            "Code Agent Starting\n"
            f"Provider: {provider}  Model: {model}\n"
            f"Task: {task}"
        )
    )

    os.chdir(working_dir)

    llm = build_model(provider, model, api_key)
    conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
    saver = SqliteSaver(conn)
    graph = build_graph(llm, checkpointer=saver)

    run_name = f"code-agent:{(task or 'resume')[:60]}"
    run_tags = [f"provider:{provider}", f"model:{model}", "app:code-agent"]
    run_metadata = {"provider": provider, "model": model, "task": task}

    config = {
        "configurable": {
            "thread_id": thread_id,
        },
        "run_name": run_name,
        "tags": run_tags,
        "metadata": run_metadata,
    }

    if resume:
        graph.update_state(
            config,
            {
                "provider": provider,
                "model": model,
                "tracing_enabled": tracing_enabled,
            },
        )

    if not resume:
        if not task:
            raise ValueError("Task is required unless --resume is set.")

        initial_state = {
            "messages": [HumanMessage(content=task)],
            "next": "planner",
            "plan": [],
            "current_step": 0,
            "final_output": None,
            "user_request": task,
            "working_dir": os.path.abspath(working_dir),
            "retry_count": 0,
            "last_error": None,
            "step_feedback": None,
            "replan_count": 0,
            "parallel_steps": [],
            "parallel_done": [],
            "parallel_completed": False,
            "parallel_step_index": None,
            "provider": provider,
            "model": model,
            "tracing_enabled": tracing_enabled,
        }
        run_input = initial_state
        _save_json(
            last_run_path,
            {
                "thread_id": thread_id,
                "task": task,
                "working_dir": os.path.abspath(working_dir),
            },
        )
    else:
        reply = console.input(f"{prompt} ").strip()
        if reply.lower() not in {"y", "yes"}:
            graph.update_state(
                config,
                {"messages": [AIMessage(content=f"User denied: {prompt}")]},
            )
        run_input = Command(resume=reply)
        if os.path.exists(last_interrupt_path):
            os.remove(last_interrupt_path)

    trace_context = (
        trace(
            run_name,
            run_type="chain",
            tags=run_tags,
            metadata=run_metadata,
        )
        if tracing_enabled
        else None
    )
    run_tree = None

    try:
        if trace_context:
            run_tree = trace_context.__enter__()
            console.print(f"LangSmith Trace: {run_tree.get_url()}")

        while True:
            interrupted = False
            for item in graph.stream(run_input, config, stream_mode="updates"):
                if isinstance(item, tuple) and len(item) == 2:
                    node_name, event = item
                else:
                    node_name, event = "", item

                if node_name:
                    console.print(f"-> {node_name}")

                if isinstance(event, dict) and "__interrupt__" in event:
                    interrupts = event["__interrupt__"]
                    prompt = interrupts[0].value if interrupts else "Confirm? [y/n]"
                    _save_json(last_interrupt_path, {"prompt": prompt})
                    reply = console.input(f"{prompt} ").strip()
                    if reply.lower() not in {"y", "yes"}:
                        graph.update_state(
                            config,
                            {
                                "messages": [
                                    AIMessage(content=f"User denied: {prompt}")
                                ]
                            },
                        )
                    run_input = Command(resume=reply)
                    if os.path.exists(last_interrupt_path):
                        os.remove(last_interrupt_path)
                    interrupted = True
                    break

                msgs = event.get("messages", []) if isinstance(event, dict) else []
                if msgs:
                    last = msgs[-1]
                    content = last.content if hasattr(last, "content") else ""
                    if isinstance(content, list):
                        content = " ".join(
                            block.get("text", "") if isinstance(block, dict) else str(block)
                            for block in content
                        )
                    if content:
                        console.print(content[:400])

                if isinstance(event, dict) and event.get("final_output"):
                    console.print(
                        Panel(
                            f"DONE\n{event['final_output']}",
                            title="Task Complete",
                        )
                    )
                    return

            if not interrupted:
                break
    finally:
        if trace_context:
            trace_context.__exit__(None, None, None)
        conn.close()
        os.chdir(original_cwd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Code AI Agent")
    parser.add_argument(
        "--provider",
        required=True,
        choices=["anthropic", "google", "openai", "mistral"],
        help="LLM provider",
    )
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--api-key", required=True, help="API key for the provider")
    parser.add_argument("--task", help="Coding task to perform")
    parser.add_argument("--dir", default=".", help="Project working directory")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the last interrupted run",
    )
    parser.add_argument(
        "--no-tracing",
        action="store_true",
        help="Disable LangSmith tracing for this run",
    )
    args = parser.parse_args()

    run_agent(
        args.provider,
        args.model,
        args.api_key,
        args.task,
        args.dir,
        args.resume,
        args.no_tracing,
    )


if __name__ == "__main__":
    main()
