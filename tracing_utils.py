"""
Helpers for LangSmith tracing metadata and LLM configs.
Defensive version - never raises, works with or without a valid API key.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def _tracing_active(state: dict) -> bool:
    """Check both the state flag AND whether the env var + key are set."""
    if not state.get("tracing_enabled", True):
        return False
    if os.environ.get("LANGCHAIN_TRACING_V2", "").lower() != "true":
        return False
    for prefix in ["LANGGRAPH", "LANGSMITH", "LANGCHAIN"]:
        key = os.environ.get(f"{prefix}_API_KEY", "").strip().strip('"').strip("'")
        if key:
            return True
    return False


def _build_tags(agent_name: str, step_index, provider, model) -> list[str]:
    tags = [f"agent:{agent_name}"]
    if step_index is not None:
        tags.append(f"step:{step_index}")
    if provider:
        tags.append(f"provider:{provider}")
    if model:
        tags.append(f"model:{model}")
    return tags


def _build_metadata(agent_name: str, step_index, provider, model) -> dict:
    return {
        k: v
        for k, v in {
            "agent": agent_name,
            "step_index": step_index,
            "provider": provider,
            "model": model,
        }.items()
        if v is not None
    }


def apply_trace_metadata(state: dict, agent_name: str, step_index=None) -> None:
    if not _tracing_active(state):
        return
    try:
        from langsmith.run_helpers import get_current_run_tree, set_run_metadata

        provider = state.get("provider")
        model = state.get("model")
        metadata = _build_metadata(agent_name, step_index, provider, model)

        if metadata:
            try:
                set_run_metadata(**metadata)
            except Exception:
                pass

        run = get_current_run_tree()
        if not run:
            return

        tags = list(run.tags or [])
        for tag in _build_tags(agent_name, step_index, provider, model):
            if tag not in tags:
                tags.append(tag)
        run.tags = tags

    except Exception as exc:
        logger.debug("apply_trace_metadata skipped: %s", exc)


def build_llm_config(state: dict, agent_name: str, step_index=None) -> dict | None:
    """
    Returns a RunnableConfig dict (or None if tracing is off/unavailable).
    Using a plain dict avoids import errors if langsmith is not installed.
    """
    if not _tracing_active(state):
        return None
    try:
        from langchain_core.runnables import RunnableConfig

        provider = state.get("provider")
        model = state.get("model")

        return RunnableConfig(
            run_name=f"{agent_name}.llm",
            tags=_build_tags(agent_name, step_index, provider, model),
            metadata=_build_metadata(agent_name, step_index, provider, model),
        )
    except Exception as exc:
        logger.debug("build_llm_config skipped: %s", exc)
        return None
