# Agents Architecture

This document explains how the agent system is structured and how control flows between agents.

## Overview

The system is built as a LangGraph state machine. A shared state object is passed between agents. A supervisor node routes execution to the next agent based on the state.

## Core Agents

### Supervisor
- Role: routing only.
- Behavior: reads state["next"] and sends control to that agent.
- Files: agents/supervisor.py, graph/builder.py

### Planner
- Role: convert the user request into a step-by-step JSON plan.
- Output: a list of steps with fields like {"step": 1, "action": "read_file", "description": "..."}.
- Files: agents/planner.py

### Executor
- Role: run the current plan step using a ReAct loop and the available tools.
- Behavior: executes one step at a time, appends results to messages, increments current_step.
- Files: agents/executor.py

### Reviewer
- Role: validate whether the task is complete.
- Behavior: if complete, calls task_done with a summary; otherwise sends control back to Planner.
- Files: agents/reviewer.py

## New Agents and Nodes

### ErrorHandler
- Role: catch tool errors and retry executor steps.
- Behavior: exponential backoff, up to 3 retries; then routes to Reviewer with a summary.
- Files: agents/error_handler.py

### StepValidator
- Role: check executor output for failure signals or new information.
- Behavior: if replanning is required, sends feedback and routes to Planner.
- Files: agents/step_validator.py

### Parallel Router / Executor / Join
- Role: fan out independent read-only steps (read_file, list_files, search_files) when safe.
- Behavior: sends parallel tasks via LangGraph Send, waits for completion, then advances the cursor.
- Files: agents/parallel_router.py, agents/parallel_executor.py, agents/parallel_join.py

## Shared State

The shared state (graph/state.py) includes:
- messages: conversation and tool outputs
- next: name of the next agent to run
- plan: list of planned steps
- current_step: index of the step being executed
- final_output: summary when done
- user_request: original task
- working_dir: base directory for file operations
- retry_count: consecutive retries for tool errors
- last_error: last tool error captured for recovery
- step_feedback: feedback used by the Planner for replanning
- parallel_steps: indices selected for fan-out
- parallel_done: indices completed by parallel workers
- parallel_completed: completion flag for parallel join
- parallel_step_index: per-task step index for parallel workers
- provider, model, tracing_enabled: tracing metadata

## Control Flow

1. main.py builds the graph and initializes the state with the user task.
2. Supervisor routes to Planner.
3. Planner creates a plan and hands control back to Supervisor.
4. Supervisor routes to Parallel Router.
5. Parallel Router either:
   - fans out read-only steps to Parallel Executor, or
   - routes to Executor for normal sequential work.
6. Executor runs one step and returns control to ErrorHandler.
7. ErrorHandler retries failures or routes to StepValidator.
8. StepValidator either:
   - routes back to Planner with feedback, or
   - returns to Supervisor for next step.
9. Parallel Join waits for all fan-out work, then advances current_step.
10. Reviewer either:
   - calls task_done and ends the graph, or
   - returns control to Planner for additional steps.

## Graph Definition

The graph is built in graph/builder.py. The Supervisor uses conditional routing based on state["next"].
Parallel fan-out is handled by Send from the Parallel Router, then joined before returning to Supervisor.
The graph ends when Reviewer signals completion.
