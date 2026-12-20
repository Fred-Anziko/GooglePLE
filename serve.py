"""
PLE Stage 2 Serve Protocol Entrypoint (`serve.py`).

Implements the official PLE serve protocol (v1) via `taskbridge.run(solve)`:
- Listens on `0.0.0.0:$PORT` (default 8080) over WebSocket.
- Receives the `task` message (`instruction`, `workdir`, `limits`, `mcp_servers`).
- Bridges all shell, file, and MCP tool calls into the remote task container
  via `taskbridge_adapter` while running the multi-agent ADK harness.
- Returns the final summary string so `taskbridge` emits `{"type": "done", "final_message": ...}`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import traceback

import taskbridge
import taskbridge_adapter
from harness import run_task

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("ple.serve")

# Stage 2 blocks external web search and custom external servers
os.environ.setdefault("PLE_OFFLINE", "1")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def _run_adk_sync(
    prompt: str,
    workspace_dir: str,
    model_api: str | None,
    session_id: str | None,
    mcp_summary: str,
) -> dict:
    return asyncio.run(
        run_task(
            prompt=prompt,
            workspace_dir=workspace_dir,
            model_api=model_api,
            session_id=session_id,
            mcp_summary=mcp_summary,
        )
    )


async def solve(session: taskbridge.Session) -> str:
    """Execute one PLE task session over `taskbridge` and return `final_message`."""
    loop = asyncio.get_running_loop()
    taskbridge_adapter.set_active_session(session, loop)
    workdir = session.workdir or os.environ.get("WORKSPACE_DIR") or "/app"
    model_api = os.environ.get("PLE_MODEL_API") or os.environ.get("MODEL_API")
    task_id = str(session.task.get("session") or "") or None

    await session.log(f"Starting google-ple-harness in workdir={workdir}")
    mcp_summary = ""
    if session.mcp_servers:
        mcp_summary = await taskbridge_adapter.discover_mcp_summary(session)
        await session.log(f"Discovered {len(session.mcp_servers)} MCP server(s).")

    try:
        task_future = asyncio.ensure_future(
            asyncio.to_thread(
                _run_adk_sync,
                session.instruction,
                workdir,
                model_api,
                task_id,
                mcp_summary,
            )
        )
        cancel_waiter = asyncio.create_task(session.cancelled.wait())
        done, pending = await asyncio.wait(
            {task_future, cancel_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for p in pending:
            p.cancel()

        if session.cancelled.is_set() and task_future not in done:
            await session.log("Task cancelled or timed out; returning best summary.")
            return session.final_message or "Task stopped at time limit; deliverables written in workspace."

        result = task_future.result()
        output = str(result.get("output") or "").strip()
        session.final_message = output or "Task completed."
        return session.final_message
    except taskbridge.Cancelled:
        return session.final_message or "Task cancelled."
    except Exception as exc:
        logger.exception("Task execution failed")
        await session.log(f"Harness error: {exc}\n{traceback.format_exc()[:1000]}")
        raise
    finally:
        taskbridge_adapter.clear_active_session()


if __name__ == "__main__":
    taskbridge.run(solve)