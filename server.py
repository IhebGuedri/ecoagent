"""
FastAPI backend exposing a WebSocket endpoint for running the agent.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import queue
import threading
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from main import run_agent

app = FastAPI()


class QueueWriter:
    """Write text into a queue for async consumers."""

    def __init__(self, output_queue: queue.Queue) -> None:
        self.output_queue = output_queue

    def write(self, text: str) -> int:
        if text:
            self.output_queue.put(text)
        return len(text)

    def flush(self) -> None:
        return None


def _coerce_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def _run_agent(payload: dict, output_queue: queue.Queue) -> None:
    writer = QueueWriter(output_queue)
    with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
        try:
            run_agent(
                provider=payload.get("provider", "openai"),
                model=payload.get("model", "gpt-4o"),
                api_key=payload.get("api_key", ""),
                task=payload.get("task"),
                working_dir=payload.get("working_dir", os.getcwd()),
                resume=_coerce_bool(payload.get("resume"), default=False),
                no_tracing=_coerce_bool(payload.get("no_tracing"), default=False),
            )
            output_queue.put({"type": "done", "status": "ok"})
        except Exception as exc:
            output_queue.put({"type": "error", "error": str(exc)})


@app.websocket("/ws/agent")
async def agent_socket(websocket: WebSocket) -> None:
    await websocket.accept()

    try:
        raw = await websocket.receive_text()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            await websocket.send_json(
                {"type": "error", "error": "Invalid JSON payload."}
            )
            await websocket.close()
            return

        output_queue: queue.Queue = queue.Queue()
        worker = threading.Thread(
            target=_run_agent,
            args=(payload, output_queue),
            daemon=True,
        )
        worker.start()

        while True:
            try:
                item = output_queue.get_nowait()
            except queue.Empty:
                if not worker.is_alive():
                    break
                await asyncio.sleep(0.1)
                continue

            if isinstance(item, dict):
                await websocket.send_json(item)
                if item.get("type") in {"done", "error"}:
                    break
            else:
                await websocket.send_json({"type": "log", "data": str(item)})

    except WebSocketDisconnect:
        return