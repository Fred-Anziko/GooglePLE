"""
Thread-safe bridge between synchronous ADK tools and PLE `taskbridge.Session`.

When `serve.py` runs under `taskbridge.run(solve)`, it registers the active
`taskbridge.Session` and its event loop here while executing the ADK Runner in a
worker thread. Tools in `developer_tools.py`, `solver_tools.py`, and `agent.py`
check `get_active_session()` and transparently execute commands, file I/O, and
MCP calls inside the remote task container (`/app`) instead of the serve
container's local filesystem.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Annotated, Any, Coroutine, Dict, Optional, Tuple, TypeVar

from pydantic import Field

T = TypeVar("T")

_LOCK = threading.RLock()
_ACTIVE_SESSION: Any = None
_ACTIVE_LOOP: Optional[asyncio.AbstractEventLoop] = None
_MCP_CLIENTS: Dict[str, Any] = {}


def set_active_session(session: Any, loop: asyncio.AbstractEventLoop) -> None:
    """Bind the active `taskbridge.Session` and its running event loop."""
    with _LOCK:
        global _ACTIVE_SESSION, _ACTIVE_LOOP
        _ACTIVE_SESSION = session
        _ACTIVE_LOOP = loop
        _MCP_CLIENTS.clear()


def clear_active_session() -> None:
    """Clear the active `taskbridge.Session` at the end of a task."""
    with _LOCK:
        global _ACTIVE_SESSION, _ACTIVE_LOOP
        _ACTIVE_SESSION = None
        _ACTIVE_LOOP = None
        _MCP_CLIENTS.clear()


def get_active_session() -> Tuple[Any, Optional[asyncio.AbstractEventLoop]]:
    """Return `(session, loop)` if running inside `serve.py`, else `(None, None)`."""
    with _LOCK:
        return _ACTIVE_SESSION, _ACTIVE_LOOP


def run_bridge(coro: Coroutine[Any, Any, T], timeout: Optional[float] = 610.0) -> T:
    """Execute a coroutine on the `taskbridge` event loop from a worker thread."""
    session, loop = get_active_session()
    if session is None or loop is None:
        raise RuntimeError("No active taskbridge.Session.")
    fut = asyncio.run_coroutine_threadsafe(coro, loop)
    return fut.result(timeout=timeout)


def bridge_exec(command: str, timeout_sec: Optional[int] = 120) -> Dict[str, Any]:
    """Run a bash command inside the remote PLE task container."""
    session, _ = get_active_session()
    if session is None:
        raise RuntimeError("No active taskbridge.Session.")
    t = max(1, min(int(timeout_sec or 120), 600))
    return run_bridge(session.exec(command, timeout_sec=t), timeout=t + 30.0)


def bridge_read_file(path: str) -> bytes:
    """Read raw file bytes from the remote PLE task container."""
    session, _ = get_active_session()
    if session is None:
        raise RuntimeError("No active taskbridge.Session.")
    return run_bridge(session.read_file(path), timeout=120.0)


def bridge_write_file(path: str, content: str | bytes) -> int:
    """Write text or bytes into the remote PLE task container."""
    session, _ = get_active_session()
    if session is None:
        raise RuntimeError("No active taskbridge.Session.")
    return run_bridge(session.write_file(path, content), timeout=120.0)


def bridge_log(text: str) -> None:
    """Best-effort log line to the PLE evaluator log."""
    session, loop = get_active_session()
    if session is None or loop is None:
        return
    try:
        asyncio.run_coroutine_threadsafe(session.log(text), loop)
    except Exception:
        pass


async def _get_or_init_mcp_client(session: Any, server_name: str) -> Any:
    import taskbridge  # local module

    with _LOCK:
        if server_name in _MCP_CLIENTS:
            return _MCP_CLIENTS[server_name]

    servers = getattr(session, "mcp_servers", None) or []
    target = None
    for s in servers:
        if s.get("name") == server_name or not server_name:
            target = s
            break
    if target is None and len(servers) == 1:
        target = servers[0]
    if target is None:
        available = [s.get("name") for s in servers]
        raise ValueError(f"MCP server '{server_name}' not found. Available: {available}")

    client = taskbridge.MCPClient(session, target["url"], client="google-ple-harness")
    await client.initialize()
    with _LOCK:
        _MCP_CLIENTS[target.get("name") or server_name] = client
    return client


async def discover_mcp_summary(session: Any) -> str:
    """Discover all MCP servers and their tools at session start."""
    servers = getattr(session, "mcp_servers", None) or []
    if not servers:
        return ""
    lines = ["Available task MCP servers and tools (call via `mcp_list_tools` / `mcp_call_tool`):"]
    for s in servers:
        name = str(s.get("name") or "apps")
        try:
            client = await _get_or_init_mcp_client(session, name)
            tools = await client.list_tools()
            tool_names = [t.get("name", "") for t in tools if isinstance(t, dict)]
            lines.append(f"- server `{name}`: tools = {tool_names}")
        except Exception as exc:
            lines.append(f"- server `{name}`: (discovery error: {exc})")
    return "\n".join(lines)


def mcp_list_tools(
    server_name: Annotated[
        str,
        Field(description="Name of the task MCP server (e.g. 'apps'). Defaults to 'apps'."),
    ] = "apps",
) -> str:
    """List tools exposed by a task MCP server inside the PLE task container."""
    session, _ = get_active_session()
    if session is None:
        return json.dumps({"status": "error", "error": "No active remote taskbridge session / MCP servers."})

    async def _list() -> Any:
        client = await _get_or_init_mcp_client(session, server_name)
        return await client.list_tools()

    try:
        tools = run_bridge(_list(), timeout=60.0)
        return json.dumps({"status": "success", "server": server_name, "tools": tools}, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "server": server_name, "error": str(exc)})


def mcp_call_tool(
    server_name: Annotated[
        str,
        Field(min_length=1, description="Name of the task MCP server (e.g. 'apps')."),
    ],
    tool_name: Annotated[
        str,
        Field(min_length=1, description="Exact name of the MCP tool to invoke."),
    ],
    arguments_json: Annotated[
        str,
        Field(description="JSON object string of tool arguments (e.g. '{}' or '{\"key\": \"val\"}')."),
    ] = "{}",
) -> str:
    """Invoke a tool on a task MCP server inside the PLE task container."""
    session, _ = get_active_session()
    if session is None:
        return json.dumps({"status": "error", "error": "No active remote taskbridge session / MCP servers."})

    try:
        args = json.loads(arguments_json or "{}")
        if not isinstance(args, dict):
            return json.dumps({"status": "error", "error": "arguments_json must decode to a JSON object."})
    except Exception as exc:
        return json.dumps({"status": "error", "error": f"Invalid arguments_json: {exc}"})

    async def _call() -> Any:
        client = await _get_or_init_mcp_client(session, server_name)
        return await client.call_tool(tool_name, args)

    try:
        result = run_bridge(_call(), timeout=120.0)
        return json.dumps({"status": "success", "server": server_name, "tool": tool_name, "result": result}, indent=2)
    except Exception as exc:
        return json.dumps({"status": "error", "server": server_name, "tool": tool_name, "error": str(exc)})
