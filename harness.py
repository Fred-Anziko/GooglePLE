"""
PLE Agent Harness Entrypoint (`harness.py`).

Adapts the ADK `autonomous_agent_team` (`agent.py`) for Physical-Engineering's
Last Exam (PLE) evaluation tasks. Supports both local execution (`--workspace`)
and remote task-container execution (`serve.py` via `taskbridge_adapter`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

import developer_tools as dev_tools
import notes_tools
import taskbridge_adapter


def _configure_workspace(workspace_dir: str) -> str:
    session, _ = taskbridge_adapter.get_active_session()
    resolved = workspace_dir if session is not None else str(Path(workspace_dir).resolve())
    os.environ["BASE_PATH"] = resolved
    dev_tools.set_base_path(resolved)
    notes_tools.set_notes_base_path(resolved)
    return resolved


def _apply_model_override(model_api: Optional[str]) -> None:
    if not model_api:
        return
    os.environ["PLE_MODEL_API"] = model_api
    if model_api.startswith("google-cloud/"):
        os.environ.setdefault("GEM_DEV_ADK_MODEL", f"openai/{model_api.split('/', 1)[1]}")
    elif "/" in model_api and not model_api.startswith(("openai/", "anthropic/", "gemini/")):
        os.environ.setdefault("GEM_DEV_ADK_MODEL", f"openai/{model_api}")
    else:
        os.environ.setdefault("GEM_DEV_ADK_MODEL", model_api)


async def run_task(
    prompt: str,
    workspace_dir: str,
    model_api: Optional[str] = None,
    user_id: str = "ple_eval",
    session_id: Optional[str] = None,
    mcp_summary: str = "",
) -> Dict[str, Any]:
    """
    Execute a single PLE task inside `workspace_dir` and return the final response.
    """
    resolved_ws = _configure_workspace(workspace_dir)
    _apply_model_override(model_api)

    import agent as agent_mod  # noqa: WPS433
    agent_mod.set_workspace(resolved_ws)
    if model_api:
        agent_mod.set_model(model_api)
    app = agent_mod.app

    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service)
    session = await session_service.create_session(
        app_name=app.name,
        user_id=user_id,
        session_id=session_id,
    )

    mcp_block = f"\n\n{mcp_summary}" if mcp_summary else ""
    task_prompt = (
        f"Project workspace directory: {resolved_ws}\n"
        "Inspect all files in the workspace, perform verified engineering calculations, "
        "write required deliverables into the workspace, and verify them before finishing."
        f"{mcp_block}\n\n"
        f"Task:\n{prompt}"
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=task_prompt)],
    )

    final_chunks: list[str] = []
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session.id,
        new_message=content,
    ):
        if getattr(event, "content", None) and getattr(event.content, "parts", None):
            for part in event.content.parts:
                text = getattr(part, "text", None)
                if text:
                    final_chunks.append(text)

    return {
        "status": "success",
        "workspace": resolved_ws,
        "session_id": session.id,
        "output": "\n".join(final_chunks).strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the PLE multi-agent harness on a task.")
    parser.add_argument("--workspace", default=os.getcwd(), help="Task workspace directory.")
    parser.add_argument("--prompt", required=True, help="Engineering task prompt.")
    parser.add_argument("--model-api", default=None, help="Optional model_api override.")
    args = parser.parse_args()

    result = asyncio.run(
        run_task(prompt=args.prompt, workspace_dir=args.workspace, model_api=args.model_api)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
