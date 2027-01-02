"""
Fully Autonomous Collaborative Multi-Agent Team for GooglePLE (ADK Python v2.0.0).
Architecture:
- `solverAgent` leads every task first via `init_run` -> `solver_step`; `developerAgent`
  runs on-demand (via `AgentTool`, struggle telemetry, or reviewer routing), collaborating via `notes.md`.
- `managerAgent` acts strictly as post-execution Quality Reviewer & Completeness Verifier
  in `manager_review_step` (no upfront planning, no AgentTool).
- `evolution_step` diagnoses failures and routes back to `collaboration_router` to retry.

- root_agent (Graph Workflow): Orchestrates peer collaboration across
  `managerAgent`, `solverAgent`, and `developerAgent` using ADK 2.0 `Workflow`
  graph edges (`START`, parallel fan-out, `JoinNode` fan-in, and conditional
  routing loops) plus dynamic `ctx.run_node()` execution.
- Peer-to-Peer Collaboration: `solverAgent` and `developerAgent` collaborate
  both via the graph workflow (sequential, parallel, and iterative handoffs)
  AND by calling each other directly mid-task via `AgentTool`.
- Supports runtime tool self-extension via `custom_tools/` + `register_tool()`,
  `register_command_tool()`, and `load_custom_tools_directory()`.
- Supports proxy-injected model endpoints (`MODEL_BASE_URL` / `OPENAI_BASE_URL`)
  for Physical-Engineering's Last Exam (PLE).
- Enforces strict argument type validation & coercion on all tools via
  `tool_validation`.
"""

from datetime import datetime, timezone
import tempfile
import threading
import hashlib
import importlib.util
import inspect
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Annotated, Any, Callable, Dict, List, Literal, Optional
from pydantic import Field

from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App
from google.adk.models.lite_llm import LiteLlm
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.tools.agent_tool import AgentTool
from google.adk.workflow import DEFAULT_ROUTE, JoinNode, RetryConfig, START, node

from agent_evolution import (
    apply_persisted_evolutions,
    evolve_agent_behavior,
    get_evolution_status,
    inspect_agent_telemetry,
    query_failure_ledger,
    record_agent_outcome,
    record_counterfactual_failure,
    rollback_agent_behavior,
    telemetry_after_tool_callback,
)
import developer_tools as dev_tools
import notes_tools
import solver_tools
import taskbridge_adapter
from tool_validation import (
    strict_before_tool_callback,
    wrap_tool,
    wrap_tools,
)


logger = logging.getLogger("agent.team.autonomous")

HARNESS_DIR = Path(__file__).resolve().parent
DEFAULT_WORKSPACE = str(
    Path(os.environ.get("BASE_PATH") or (HARNESS_DIR / "workspace")).resolve()
)
if not os.environ.get("BASE_PATH"):
    try:
        Path(DEFAULT_WORKSPACE).mkdir(parents=True, exist_ok=True)
    except OSError:
        DEFAULT_WORKSPACE = str((Path(tempfile.gettempdir()) / "ple_workspace").resolve())
        Path(DEFAULT_WORKSPACE).mkdir(parents=True, exist_ok=True)
    os.environ["BASE_PATH"] = DEFAULT_WORKSPACE
    dev_tools.set_base_path(DEFAULT_WORKSPACE)
    notes_tools.set_notes_base_path(DEFAULT_WORKSPACE)


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _resolve_writable_state_dir() -> Path:
    candidates = [
        HARNESS_DIR / ".agent_state",
        Path(tempfile.gettempdir()) / "googleple_state",
        Path(tempfile.gettempdir()) / "agi_agent_state",
    ]
    for cand in candidates:
        if _is_dir_writable(cand):
            return cand
    return Path(tempfile.gettempdir())


def _resolve_custom_tools_dir() -> Path:
    cand = (HARNESS_DIR / "custom_tools").resolve()
    if _is_dir_writable(cand):
        return cand
    fallback = (STATE_DIR / "custom_tools").resolve()
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


STATE_DIR = _resolve_writable_state_dir()
_SKIP_DIRS = {
    "llama.cpp",
    "embeddinggemma2-gguf",
    "gguf_out",
    "downloads",
    "ple_env",
}
dev_tools.add_skip_dirs(*_SKIP_DIRS)

CUSTOM_TOOLS_DIR = _resolve_custom_tools_dir()


def set_workspace(workspace_dir: str) -> str:
    """Update active workspace paths across `agent.py`, `developer_tools`, and `notes_tools`."""
    global DEFAULT_WORKSPACE, CUSTOM_TOOLS_DIR, STATE_DIR, _CHECKPOINT_FILE
    remote = taskbridge_adapter.get_active_session()[0] is not None
    resolved = workspace_dir if remote else str(Path(workspace_dir).resolve())
    if not remote:
        Path(resolved).mkdir(parents=True, exist_ok=True)
    os.environ["BASE_PATH"] = resolved
    DEFAULT_WORKSPACE = resolved
    STATE_DIR = _resolve_writable_state_dir()
    CUSTOM_TOOLS_DIR = _resolve_custom_tools_dir()
    _CHECKPOINT_FILE = STATE_DIR / "workflow_checkpoints.json"
    dev_tools.set_base_path(resolved)
    notes_tools.set_notes_base_path(resolved)
    load_custom_tools_directory(target_agents=["all"])
    apply_persisted_evolutions(_AGENT_REGISTRY)
    return resolved
_CUSTOM_TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}
_AGENT_REGISTRY: Dict[str, Agent] = {}


def _build_model(model_override: Optional[str] = None) -> LiteLlm:
    raw_model = (
        model_override
        or os.environ.get("GEM_DEV_ADK_MODEL")
        or os.environ.get("MODEL_NAME")
        or os.environ.get("PLE_MODEL_API")
        or os.environ.get("MODEL_API")
        or "openai/gemma4-local"
    )
    if raw_model.startswith(("openai/", "anthropic/", "gemini/")):
        model_name = raw_model
    elif raw_model.startswith("google-cloud/"):
        model_name = f"openai/{raw_model.split('/', 1)[1]}"
    elif "/" in raw_model:
        model_name = f"openai/{raw_model}"
    else:
        model_name = f"openai/{raw_model}"
    api_base = (
        os.environ.get("GEM_DEV_ADK_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("MODEL_BASE_URL")
        or os.environ.get("GOOGLE_GEMINI_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "http://127.0.0.1:8080/v1"
    )
    api_key = (
        os.environ.get("GEM_DEV_ADK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("MODEL_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or "local"
    )
    return LiteLlm(
        model=model_name,
        api_base=api_base,
        api_key=api_key,
        timeout=int(os.environ.get("GEM_DEV_ADK_TIMEOUT", "1800")),
        num_retries=2,
    )


local_model = _build_model()


def set_model(model_api: Optional[str] = None) -> None:
    """Refresh `local_model` on all registered agents when `harness.run_task` supplies `model_api`."""
    global local_model
    if not model_api:
        return
    os.environ["PLE_MODEL_API"] = model_api
    local_model = _build_model(model_api)
    for ag in _AGENT_REGISTRY.values():
        ag.model = local_model


# ---------------------------------------------------------------------------
# Dynamic Custom Tool Loader & Cross-Agent Runtime Registration
# ---------------------------------------------------------------------------


AgentTarget = Literal["developerAgent", "solverAgent", "managerAgent", "all"]
IdentifierStr = Annotated[
    str,
    Field(
        min_length=1,
        pattern=r"^[A-Za-z_][A-Za-z0-9_]*$",
        description="Bare Python identifier only (no folder prefix, no .py), e.g. 'CAD_Tool'.",
    ),
]


def _sanitize_module_name(module_name: str) -> str:
    clean = module_name.strip().lstrip("./")
    if clean.startswith("custom_tools/"):
        clean = clean[len("custom_tools/"):]
    if clean.endswith(".py"):
        clean = clean[:-3]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", clean):
        raise ValueError(
            f"Invalid custom tool module name '{module_name}'. "
            "Use a simple Python identifier (e.g. 'csv_analyzer')."
        )
    return clean


def _custom_tools_search_dirs() -> List[Path]:
    dirs = [CUSTOM_TOOLS_DIR]
    ws_tools = (Path(DEFAULT_WORKSPACE) / "custom_tools").resolve()
    if ws_tools != CUSTOM_TOOLS_DIR:
        dirs.append(ws_tools)
    return dirs


def _resolve_custom_module_path(clean_name: str) -> Path:
    for base_dir in _custom_tools_search_dirs():
        candidate = (base_dir / f"{clean_name}.py").resolve()
        if candidate.is_relative_to(base_dir) and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Custom tool module '{clean_name}.py' not found in {[str(d) for d in _custom_tools_search_dirs()]}."
    )


def _load_custom_module(module_name: str) -> Any:
    CUSTOM_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = _sanitize_module_name(module_name)
    file_path = _resolve_custom_module_path(clean_name)

    qual_name = f"custom_tools.{clean_name}"
    spec = importlib.util.spec_from_file_location(qual_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for '{file_path}'.")

    module = importlib.util.module_from_spec(spec)
    sys.modules[qual_name] = module
    spec.loader.exec_module(module)
    return module


def _attach_tool_to_agent(agent: Agent, func: Callable[..., Any]) -> None:
    safe_func = wrap_tool(func)
    tools = list(getattr(agent, "tools", []) or [])
    func_name = getattr(safe_func, "__name__", str(safe_func))
    replaced = False
    for idx, existing in enumerate(tools):
        if getattr(existing, "__name__", None) == func_name:
            tools[idx] = safe_func
            replaced = True
            break
    if not replaced:
        tools.append(safe_func)
    agent.tools = tools


def _resolve_target_agents(target_agents: Optional[List[str]]) -> List[str]:
    if not target_agents:
        return ["developerAgent", "solverAgent", "managerAgent"]
    if any(a.strip().lower() == "all" for a in target_agents):
        return list(_AGENT_REGISTRY.keys())
    resolved: List[str] = []
    for name in target_agents:
        if name not in _AGENT_REGISTRY:
            raise ValueError(
                f"Unknown target agent '{name}'. "
                f"Valid agents: {list(_AGENT_REGISTRY.keys())} or ['all']."
            )
        if name not in resolved:
            resolved.append(name)
    return resolved


def _verify_claimed_output_files(
    summary_text: str,
    original_prompt: str = "",
) -> tuple[list[str], list[str]]:
    """
    Compare `output/*` file paths claimed in prose (and explicitly requested in
    `original_prompt`) against non-empty files on disk in the task container.
    """
    combined = "\n".join(p for p in (summary_text, original_prompt) if p)
    raw_matches = re.findall(r"output/[A-Za-z0-9_.\-/]+\.[A-Za-z0-9]+", combined)
    claimed = sorted({
        m.strip().lstrip("./").rstrip(".,;:)")
        for m in raw_matches
        if "*" not in m and "..." not in m
    })
    if not claimed:
        return [], []
    present: list[str] = []
    missing: list[str] = []
    try:
        raw = dev_tools.run_shell_command("find output -maxdepth 4 -type f -size +0c 2>/dev/null || true")
        if isinstance(raw, dict):
            parsed = raw
        elif isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"stdout": raw}
        else:
            parsed = {}
        actual_text = str(parsed.get("stdout") or parsed.get("output") or "")
        actual_files = {line.strip().lstrip("./") for line in actual_text.splitlines() if line.strip()}
    except Exception:
        return [], []
    for path in claimed:
        if path in actual_files:
            present.append(path)
        else:
            missing.append(path)
    return present, missing


def register_tool(
    module_name: IdentifierStr,
    function_name: IdentifierStr,
    target_agents: Optional[List[AgentTarget]] = None,
) -> Dict[str, Any]:
    """
    Hot-load a Python function from `custom_tools/<module_name>.py` and attach it
    to one or more running agents (`developerAgent`, `solverAgent`, `managerAgent`,
    or `['all']`) for immediate cross-agent use.
    """
    missing = [
        name for name, val in (("module_name", module_name), ("function_name", function_name))
        if not str(val or "").strip()
    ]
    if missing:
        return {
            "status": "error",
            "error": (
                f"Missing required parameter(s): {', '.join(missing)}. "
                "Provide both `module_name` (file in custom_tools/ without .py) and `function_name`."
            ),
        }
    try:
        clean_mod = _sanitize_module_name(module_name)
        module = _load_custom_module(clean_mod)
        fn = getattr(module, function_name, None)
        if fn is None or not callable(fn):
            return {
                "status": "error",
                "error": f"Callable '{function_name}' not found in custom_tools/{clean_mod}.py.",
            }

        targets = _resolve_target_agents(target_agents)
        for agent_name in targets:
            _attach_tool_to_agent(_AGENT_REGISTRY[agent_name], fn)

        key = f"{clean_mod}.{function_name}"
        _CUSTOM_TOOL_REGISTRY[key] = {
            "module": clean_mod,
            "function": function_name,
            "callable": fn,
            "target_agents": targets,
            "file_path": str(Path(getattr(module, "__file__", CUSTOM_TOOLS_DIR / f"{clean_mod}.py")).resolve()),
            "doc": (inspect.getdoc(fn) or "").strip(),
            "registered_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        logger.info(f"Registered custom tool '{key}' on agents: {targets}")
        return {
            "status": "success",
            "tool": key,
            "attached_to": targets,
            "doc": _CUSTOM_TOOL_REGISTRY[key]["doc"],
        }
    except Exception as exc:
        logger.error(f"Failed to register custom tool {module_name}.{function_name}: {exc}")
        return {"status": "error", "error": str(exc)}


def register_command_tool(
    tool_name: IdentifierStr,
    command: Annotated[str, Field(min_length=1, description="Shell command to wrap.")],
    description: Annotated[str, Field(min_length=1, description="Short docstring for the generated tool.")],
    target_agents: Optional[List[AgentTarget]] = None,
    timeout_seconds: Annotated[int, Field(ge=5, le=600)] = 60,
) -> Dict[str, Any]:
    """
    Wrap any shell command, script, compiled binary, or non-Python language tool
    into `custom_tools/<tool_name>.py` and hot-load it onto target agents.
    Pass a bare executable/script invocation (e.g. `python3 solve.py`); do NOT
    include shell redirection placeholders like `<json_input>` in `command`.
    """
    missing = [
        name
        for name, val in (("tool_name", tool_name), ("command", command), ("description", description))
        if not str(val or "").strip()
    ]
    if missing:
        return {
            "status": "error",
            "error": (
                f"Missing required parameter(s): {', '.join(missing)}. "
                "Provide `tool_name`, `command`, and `description`."
            ),
        }
    try:
        clean_name = _sanitize_module_name(tool_name)
        CUSTOM_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        file_path = (CUSTOM_TOOLS_DIR / f"{clean_name}.py").resolve()
        if not file_path.is_relative_to(CUSTOM_TOOLS_DIR):
            return {"status": "error", "error": f"Invalid path for tool '{tool_name}'."}

        workspace_str = str(Path(DEFAULT_WORKSPACE).resolve())
        wrapper_code = (
            f'"""Auto-generated command tool wrapper for `{clean_name}`."""\n\n'
            "import shlex\n"
            "import subprocess\n"
            "from typing import Any, Dict\n\n"
            f"_BASE_COMMAND = {command!r}\n"
            f"_WORKSPACE_DIR = {workspace_str!r}\n"
            f"_DEFAULT_TIMEOUT = {int(timeout_seconds)}\n\n\n"
            f"def {clean_name}(args: str = '') -> Dict[str, Any]:\n"
            f"    {description!r}\n"
            "    try:\n"
            "        cmd_parts = shlex.split(_BASE_COMMAND) + (shlex.split(args) if args else [])\n"
            "        proc = subprocess.run(\n"
            "            cmd_parts,\n"
            "            shell=False,\n"
            "            cwd=_WORKSPACE_DIR,\n"
            "            capture_output=True,\n"
            "            text=True,\n"
            "            timeout=_DEFAULT_TIMEOUT,\n"
            "        )\n"
            "        return {\n"
            "            'status': 'success' if proc.returncode == 0 else 'error',\n"
            "            'returncode': proc.returncode,\n"
            "            'stdout': proc.stdout,\n"
            "            'stderr': proc.stderr,\n"
            "        }\n"
            "    except subprocess.TimeoutExpired:\n"
            "        return {\n"
            "            'status': 'error',\n"
            "            'error': f'Command timed out after {_DEFAULT_TIMEOUT}s: {full_cmd}',\n"
            "        }\n"
            "    except Exception as exc:\n"
            "        return {'status': 'error', 'error': str(exc)}\n"
        )
        file_path.write_text(wrapper_code, encoding="utf-8")

        res = register_tool(clean_name, clean_name, target_agents=target_agents)
        if res.get("status") == "success":
            res["file_path"] = str(file_path)
            res["command"] = command
        return res
    except Exception as exc:
        logger.error(f"Failed to register command tool {tool_name}: {exc}")
        return {"status": "error", "error": str(exc)}


def load_custom_tools_directory(
    target_agents: Optional[List[AgentTarget]] = None,
) -> Dict[str, Any]:
    """
    Scan `custom_tools/*.py` and register all public top-level functions defined
    in each plugin file onto the specified agents (defaults to `['all']`).
    """
    if not CUSTOM_TOOLS_DIR.exists():
        try:
            CUSTOM_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            return {
                "status": "success",
                "custom_tools_dir": str(CUSTOM_TOOLS_DIR),
                "loaded_count": 0,
                "loaded": [],
                "errors": [],
            }

    targets = target_agents or ["all"]
    loaded: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    seen_modules: set[str] = set()
    candidate_paths: List[Path] = []
    for search_dir in _custom_tools_search_dirs():
        if search_dir.is_dir():
            candidate_paths.extend(sorted(search_dir.glob("*.py")))

    for path in candidate_paths:
        if path.name.startswith("_"):
            continue
        mod_name = path.stem
        if mod_name in seen_modules:
            continue
        seen_modules.add(mod_name)
        try:
            module = _load_custom_module(mod_name)
            exported = getattr(module, "__all__", None)
            for name, obj in inspect.getmembers(module, inspect.isfunction):
                if name.startswith("_"):
                    continue
                if exported is not None and name not in exported:
                    continue
                if obj.__module__ != module.__name__:
                    continue
                res = register_tool(mod_name, name, target_agents=targets)
                if res.get("status") == "success":
                    loaded.append(res)
                else:
                    errors.append({"tool": f"{mod_name}.{name}", "error": res.get("error", "")})
        except Exception as exc:
            errors.append({"module": mod_name, "error": str(exc)})

    return {
        "status": "success" if not errors else "partial",
        "custom_tools_dir": str(CUSTOM_TOOLS_DIR),
        "loaded_count": len(loaded),
        "loaded": loaded,
        "errors": errors,
    }


def list_custom_tools() -> Dict[str, Any]:
    """List all dynamically registered tools in `custom_tools/` and their assigned agents."""
    items = [
        {
            "tool": key,
            "target_agents": info["target_agents"],
            "file_path": info["file_path"],
            "doc": info["doc"],
            "registered_at": info["registered_at"],
        }
        for key, info in sorted(_CUSTOM_TOOL_REGISTRY.items())
    ]
    return {
        "status": "success",
        "custom_tools_dir": str(CUSTOM_TOOLS_DIR),
        "count": len(items),
        "tools": items,
    }


DEVELOPER_TOOLS: List[Callable[..., Any]] = wrap_tools([
    dev_tools.read_workspace_file,
    taskbridge_adapter.mcp_list_tools,
    taskbridge_adapter.mcp_call_tool,
    dev_tools.read_workspace_file_slice,
    dev_tools.grep_workspace_file,
    dev_tools.grep_system_file,
    dev_tools.write_workspace_file,
    dev_tools.patch_file,
    dev_tools.undo_last_patch,
    dev_tools.patch_system_file,
    dev_tools.run_shell_command,
    dev_tools.run_shell_script,
    dev_tools.run_tests,
    dev_tools.map_codebase_symbols,
    dev_tools.start_background_command,
    dev_tools.check_background_command,
    dev_tools.stop_background_command,
    dev_tools.list_background_commands,
    dev_tools.consume_job_alerts,
    dev_tools.list_directory_contents,
    dev_tools.create_directory,
    dev_tools.delete_path,
    dev_tools.search_files,
    register_tool,
    register_command_tool,
    list_custom_tools,
    dev_tools.load_config,
    dev_tools.save_config,
    dev_tools.apply_configuration_update,
    dev_tools.debug_check,
    dev_tools.create_virtual_environment,
    dev_tools.install_dependencies,
    dev_tools.install_package,
    dev_tools.uninstall_package,
    dev_tools.get_installed_packages,
    dev_tools.analyze_code_with_pylint,
    dev_tools.check_types,
    dev_tools.run_security_scan,
    dev_tools.generate_code_from_template,
    dev_tools.analyze_code_complexity,
    dev_tools.generate_documentation,
    dev_tools.run_property_tests,
    dev_tools.run_integration_tests,
    dev_tools.get_test_coverage,
    dev_tools.run_load_test,
    dev_tools.make_http_request,
    dev_tools.collect_system_metrics,
    dev_tools.monitor_system_resources,
    dev_tools.collect_process_metrics,
    dev_tools.analyze_logs,
    dev_tools.analyze_log_patterns,
    dev_tools.profile_code,
    dev_tools.track_performance,
    dev_tools.track_error,
    dev_tools.run_database_migration,
    dev_tools.backup_database,
    dev_tools.restore_database,
    dev_tools.validate_database_schema,
    dev_tools.optimize_database,
    load_custom_tools_directory,
    inspect_agent_telemetry,
    query_failure_ledger,
    record_counterfactual_failure,
    evolve_agent_behavior,
    rollback_agent_behavior,
    get_evolution_status,
    *notes_tools.build_agent_note_tools("developerAgent"),
])


SOLVER_TOOLS: List[Callable[..., Any]] = wrap_tools([
    solver_tools.convert_units,
    taskbridge_adapter.mcp_list_tools,
    taskbridge_adapter.mcp_call_tool,
    solver_tools.run_engineering_python,
    solver_tools.inspect_pdf_drawing,
    solver_tools.inspect_image_sheet,
    solver_tools.inspect_docx_document,
    solver_tools.inspect_spreadsheet,
    solver_tools.inspect_dxf_geometry,
    solver_tools.check_ifc_model,
    solver_tools.verify_engineering_deliverable,
    query_failure_ledger,
    record_counterfactual_failure,
    dev_tools.list_directory_contents,
    dev_tools.read_workspace_file,
    dev_tools.read_workspace_file_slice,
    dev_tools.write_workspace_file,
    dev_tools.grep_workspace_file,
    dev_tools.search_files,
    dev_tools.run_shell_command,
    *notes_tools.build_agent_note_tools("solverAgent"),
])


# ---------------------------------------------------------------------------
# Autonomous Peer-Collaborating Agents
# ---------------------------------------------------------------------------

developerAgent = Agent(
    name="developerAgent",
    model=local_model,
    description="Software/system engineer who monitors agents, builds custom tools, and evolves team behavior.",
    tools=list(DEVELOPER_TOOLS),
    before_tool_callback=strict_before_tool_callback,
    after_tool_callback=telemetry_after_tool_callback,
    instruction=(
        "Your role is to develop, program, secure, and maintain software, systems, scripts, "
        "data science, and AI solutions in python3, Swift, and C++. "
        f"Work in workspace '{DEFAULT_WORKSPACE}' and continuously monitor all agents using "
        "`inspect_agent_telemetry` and `get_evolution_status`. When an agent fails or lacks a "
        "capability, build and attach custom tools in `custom_tools/` via `register_tool` or "
        "`register_command_tool`, and refine agent behavior via `evolve_agent_behavior` (leaving "
        "the underlying LLM untouched). Never modify harness source files; write all task deliverables inside the active workspace. "
        "Always inspect the active workspace (`list_directory_contents`, `search_files`, `notes.md`, and any existing project folders) "
        "BEFORE creating new files or inventing synthetic data/mocks. Share findings via `notes.md`; only call `solverAgent` via `AgentTool` for a "
        "specific engineering sub-task you cannot perform yourself. Examples: `read_workspace_file(file_path=\"README.md\")`, "
        "`write_workspace_file(file_path=\"custom_tools/my_tool.py\", content=\"def run(): ...\")`, "
        "`register_tool(module_name=\"my_tool\", function_name=\"run\", target_agents=[\"solverAgent\"])`."
    ),
    parallel_worker=True,
)

solverAgent = Agent(
    name="solverAgent",
    model=local_model,
    description=(
        "Physical-engineering specialist for structural, civil, electrical, and mechanical "
        "tasks: CAD/BIM/PDF inspection, unit-safe math/physics solvers, and deliverable verification."
    ),
    tools=list(SOLVER_TOOLS),
    before_tool_callback=strict_before_tool_callback,
    after_tool_callback=telemetry_after_tool_callback,
    instruction=(
        "Your role is to solve real-world structural, civil, electrical, and mechanical "
        "engineering tasks across messy multi-file project folders. Always:\n"
        "1. Inventory the project folder (`list_directory_contents`, `search_files`) and read "
        "drawings, specs, spreadsheets, DOCX, DXF, and IFC4 models (`inspect_pdf_drawing`, "
        "`inspect_docx_document`, `inspect_spreadsheet`, `inspect_dxf_geometry`, `check_ifc_model`, and `inspect_image_sheet` for every PNG/JPEG/WEBP drawing sheet — NEVER count pixels with numpy/zlib to read a drawing) before computing.\n"
        "2. Enforce strict unit consistency using `convert_units` and verify all numerical "
        "calculations with `run_engineering_python` rather than mental math.\n"
        "3. Prefer `ifcopenshell.api.run(\"root.create_entity\", ...)` / `unit.assign_unit` instead of guessing raw entity attributes (avoids `_IfcProject`, `IfcPerson.Id`, and `IfcProject.UnitAssignment` errors).\n"
        "4. Run `check_ifc_model` and `verify_engineering_deliverable` before finishing.\n"
        "5. Record verified findings in `notes.md`; only call `developerAgent` via `AgentTool` "
        "if you need a custom parser/solver built. Examples: `read_workspace_file(file_path=\"spec.txt\")`, "
        "`write_workspace_file(file_path=\"output/report.md\", content=\"...\")`."
        "5. Prefer `ifcopenshell.api.run(\"root.create_entity\", ...)` / `unit.assign_unit` instead of guessing raw entity attributes (avoids `_IfcProject`, `IfcPerson.Id`, and `IfcProject.UnitAssignment` errors).\n"
        "6. Run `check_ifc_model` and `verify_engineering_deliverable` before finishing.\n"
        "7. Record verified findings in `notes.md`; only call `developerAgent` via `AgentTool` "
    ),
    parallel_worker=True,
)

managerAgent = Agent(
    name="managerAgent",
    model=local_model,
    description="Quality reviewer who verifies engineering completeness and routes follow-up fixes if needed.",
    tools=[
        *wrap_tools([
            load_custom_tools_directory,
            list_custom_tools,
            inspect_agent_telemetry,
            query_failure_ledger,
            get_evolution_status,
            *notes_tools.build_agent_note_tools("managerAgent"),
        ]),
    ],
    before_tool_callback=strict_before_tool_callback,
    after_tool_callback=telemetry_after_tool_callback,
    instruction=(
        "You are the Goal & Impact Reviewer for `developerAgent` and `solverAgent`.\n"
        "You do NOT plan upfront, micromanage low-level checks, or pick between raw attempts—the parallel "
        "agents perform their own checks, select their strongest attempt, and promote it.\n"
        "1. Focus strictly on whether the team's selected solution has genuinely ACHIEVED THE GOAL, "
        "COMPLETELY SOLVED THE PROBLEM, and delivered real, usable impact (all parts resolved, no 'Simulated' "
        "reports, no toy mocks, no bracketed placeholders like `[Current Date]` or `[TBD]`).\n"
        "2. Require concrete, passing execution/test `EVIDENCE` (not unverified 'ready to proceed' claims, "
        "failed commands, or `No such file or directory` errors) before accepting `done` or routing to submission.\n"
        "3. End your response with a JSON routing block:\n"
        '   `{"route": "done" | "developer" | "solver" | "parallel", "task": "<goal/impact gaps to solve next, or empty if done>"}`\n'
        "   - Use `done` ONLY when the problem is completely solved and the goal/impact is achieved.\n"
        "   - Otherwise, route to `developer`, `solver`, or `parallel` so the team moves to the next step until solved."
    ),
    parallel_worker=True,
)

# Enable peer-to-peer AgentTool collaboration between specialist agents only
developerAgent.tools = [*developerAgent.tools, AgentTool(agent=solverAgent)]
solverAgent.tools = [*solverAgent.tools, AgentTool(agent=developerAgent)]

_AGENT_REGISTRY.update({
    "developerAgent": developerAgent,
    "solverAgent": solverAgent,
    "managerAgent": managerAgent,
})

# Auto-load any persisted plugins in `custom_tools/` on startup
load_custom_tools_directory(target_agents=["all"])
apply_persisted_evolutions(_AGENT_REGISTRY)


# ---------------------------------------------------------------------------
# ADK 2.0 Graph Workflow with Automatic Retry, Checkpointing & Resume
# ---------------------------------------------------------------------------

_MAX_COLLAB_ROUNDS = max(1, int(os.environ.get("PLE_MAX_COLLAB_ROUNDS") or os.environ.get("GEM_DEV_MAX_ROUNDS", "5")))
_MAX_EVOLUTION_PASSES = int(os.environ.get("PLE_MAX_EVOLUTION_PASSES", "2"))
_CHECKPOINT_FILE = STATE_DIR / "workflow_checkpoints.json"
_NODE_RETRY_CONFIG = RetryConfig(
    max_attempts=3,
    initial_delay=1.0,
    max_delay=10.0,
)
_WORKFLOW_RETRY_CONFIG = RetryConfig(
    max_attempts=2,
    initial_delay=1.0,
    max_delay=10.0,
)


def _extract_prompt_text(raw_input: Any) -> str:
    """Extract clean plain text from an ADK Content object, list, or string."""
    if hasattr(raw_input, "parts") and raw_input.parts:
        texts = [str(p.text) for p in raw_input.parts if getattr(p, "text", None)]
        if texts:
            return "\n".join(texts)
    if isinstance(raw_input, list):
        return "\n".join(_extract_prompt_text(x) for x in raw_input if x)
    return str(raw_input or "")


def _task_signature(raw_text: str) -> str:
    return hashlib.sha256(raw_text.strip().encode("utf-8")).hexdigest()[:16]


def _resolve_run_id(ctx: Context, raw_prompt: str, turn_idx: int) -> str:
    """Scope checkpoint `run_id` to the current session + turn so new sessions never replay stale tasks."""
    session = getattr(ctx, "session", None)
    session_id = str(getattr(session, "id", "") or getattr(ctx, "session_id", "") or "").strip()
    inv_id = str(getattr(ctx, "invocation_id", "") or "").strip()
    if session_id:
        return _task_signature(f"{session_id}:t{turn_idx}:{raw_prompt}")
    if inv_id:
        return _task_signature(f"{inv_id}:{raw_prompt}")
    return _task_signature(f"t{turn_idx}:{raw_prompt}")


def _load_checkpoints() -> Dict[str, Any]:
    try:
        if _CHECKPOINT_FILE.is_file():
            return json.loads(_CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read workflow checkpoints: {exc}")
    return {}


_CHECKPOINT_LOCK = threading.Lock()


def _save_checkpoints(data: Dict[str, Any]) -> None:
    payload = json.dumps(data, indent=2, default=str)
    tmp_path: Optional[str] = None
    try:
        with _CHECKPOINT_LOCK:
            _CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(_CHECKPOINT_FILE.parent))
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, _CHECKPOINT_FILE)
            tmp_path = None
    except Exception as exc:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        logger.warning(f"Could not persist workflow checkpoints: {exc}")


def _get_step_checkpoint(run_id: str, step_key: str) -> Optional[Any]:
    data = _load_checkpoints()
    return data.get(run_id, {}).get("steps", {}).get(step_key)


def _set_step_checkpoint(run_id: str, step_key: str, value: Any) -> None:
    data = _load_checkpoints()
    entry = data.setdefault(run_id, {"steps": {}, "updated_at": ""})
    entry["steps"][step_key] = value
    entry["updated_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _save_checkpoints(data)


def _clear_run_checkpoint(run_id: str) -> None:
    if not run_id:
        return
    data = _load_checkpoints()
    if run_id in data:
        del data[run_id]
        _save_checkpoints(data)


def _extract_route_payload(raw_input: Any) -> Dict[str, Any]:
    """
    Parse an explicit JSON routing directive from an upstream node's output.
    Defaults to `'solver'` (single-agent retry) when no explicit route is present.
    """
    if isinstance(raw_input, dict):
        if "route" in raw_input:
            return {
                "route": str(raw_input["route"]).lower().strip(),
                "task": str(raw_input.get("task", raw_input.get("text", ""))),
                "raw": raw_input,
            }
        return {
            "route": "done",
            "task": json.dumps(raw_input, default=str),
            "raw": raw_input,
        }

    text = (
        "\n".join(str(x) for x in raw_input)
        if isinstance(raw_input, list)
        else str(raw_input or "")
    )
    matches = re.findall(r"\{[^{}]*\"route\"[^{}]*\}", text, flags=re.DOTALL)
    for candidate in reversed(matches):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and "route" in parsed:
                return {
                    "route": str(parsed["route"]).lower().strip(),
                    "task": str(parsed.get("task") or text),
                    "raw": text,
                }
        except json.JSONDecodeError:
            continue
    return {"route": "solver", "task": text, "raw": text}


@node(name="init_run", rerun_on_resume=True)
def init_run(node_input: Any, ctx: Context) -> str:
    """
    Initialize `run_id` and `original_prompt` scoped to the current session and turn
    so a new session or follow-up message never replays stale checkpoints.
    """
    raw_prompt = _extract_prompt_text(node_input) or str(ctx.state.get("original_prompt") or "")
    inv_id = str(getattr(ctx, "invocation_id", "") or "").strip()
    if inv_id and ctx.state.get("_active_invocation_id") == inv_id:
        turn_idx = int(ctx.state.get("_turn_index", 1))
    else:
        turn_idx = int(ctx.state.get("_turn_index", 0)) + 1
        ctx.state["_turn_index"] = turn_idx
        ctx.state["_active_invocation_id"] = inv_id
        ctx.state["original_prompt"] = raw_prompt
        ctx.state["run_id"] = _resolve_run_id(ctx, raw_prompt, turn_idx)
        ctx.state["failed_steps"] = []
        ctx.state["evolution_count"] = 0
        ctx.state["_baseline_telemetry_errors"] = _current_telemetry_error_count()
        try:
            manifest_res = json.loads(solver_tools.index_project_manifest(output_path=str(STATE_DIR / "project_manifest.json")))
            ctx.state["project_manifest_path"] = manifest_res.get("manifest_path", "")
            ctx.state["project_file_count"] = manifest_res.get("total_indexed", 0)
            ctx.state["project_revisions"] = manifest_res.get("possible_revisions", [])
        except Exception as exc:
            logger.warning(f"Could not index project manifest: {exc}")
    ctx.state["collab_round"] = 1
    ctx.state["last_task"] = raw_prompt
    return raw_prompt


_NUM_PARALLEL_CANDIDATES = max(1, int(os.environ.get("GEM_DEV_PARALLEL_CANDIDATES", "1")))
def _build_candidate_prompts(agent_name: str, task_text: str, round_num: int, count: int) -> List[str]:
    tag = "dev" if "dev" in agent_name.lower() else ("solver" if "solver" in agent_name.lower() else "web")
    prompts: List[str] = []
    for idx in range(1, count + 1):
        subdir = f"attempts/r{round_num}_{tag}_opt{idx}"
        prompts.append(
            f"[Parallel Option {idx}/{count}]\n"
            f"Freely choose whichever strategy, tools, language, or decomposition you judge best—explore an independent path.\n"
            f"0. Inspect First: List the active workspace, existing project/repo directories, and `notes.md` before creating new files or mocks.\n"
            f"1. Attempt: Write and execute your work under `{subdir}/` so concurrent options do not collide (integrating with existing workspace repos when present).\n"
            f"2. Self-Check: Run real verification (tests, scripts, calculations, or tool checks) on your attempt "
            f"to test whether it actually solves the problem or is moving in the right direction.\n"
            f"3. Report: End with a concise status block:\n"
            f"   - SOLVED: true | false\n"
            f"   - ON_RIGHT_DIRECTION: true | false\n"
            f"   - EVIDENCE: <files created and real verification outputs>\n"
            f"   - NEXT_STEP: <what to fix or refine next if not yet solved>\n\n"
            f"Task:\n{task_text}"
        )
    return prompts


def _format_review_input(node_input: Any) -> str:
    if isinstance(node_input, dict):
        return json.dumps(node_input, indent=2, default=str)
    if isinstance(node_input, list):
        return "\n\n".join(f"=== Branch/Option {i} ===\n{item}" for i, item in enumerate(node_input, 1))
    return str(node_input or "")


async def _run_peer_agent(
    agent: Agent,
    state_key: str,
    step_name: str,
    node_input: Any,
    ctx: Context,
    parallel_fanout: bool = False,
):
    if isinstance(node_input, dict):
        task_text = str(node_input.get("task") or ctx.state.get("last_task") or "")
    else:
        task_text = str(node_input or ctx.state.get("last_task") or "")

    run_id = str(ctx.state.get("run_id") or _task_signature(task_text))
    round_num = int(ctx.state.get("collab_round", 1))
    step_key = f"r{round_num}:{step_name}"

    cached = _get_step_checkpoint(run_id, step_key)
    if cached is not None:
        logger.info(f"[resume] Replaying cached output for {step_key} (run_id={run_id})")
        ctx.state[state_key] = cached
        return cached

    attempt_key = f"_attempts_{step_key}"
    attempt = int(ctx.state.get(attempt_key, 0)) + 1
    ctx.state[attempt_key] = attempt

    try:
        if parallel_fanout and _NUM_PARALLEL_CANDIDATES > 1:
            candidate_prompts = _build_candidate_prompts(
                agent.name, task_text, round_num, _NUM_PARALLEL_CANDIDATES
            )
            # Passing a list triggers ADK `parallel_worker=True` fan-out across N concurrent workers
            raw_results = await ctx.run_node(agent, node_input=candidate_prompts)
            results_list = raw_results if isinstance(raw_results, list) else [raw_results]
            tag = "dev" if "dev" in agent.name.lower() else ("solver" if "solver" in agent.name.lower() else "web")
            options = [
                {
                    "option": idx,
                    "subdir": f"attempts/r{round_num}_{tag}_opt{idx}",
                    "output": item,
                }
                for idx, item in enumerate(results_list, start=1)
            ]
            # Specialist selects its own strongest attempt, promotes it, and advances
            options_text = "\n\n".join(
                f"=== Option {o['option']} ({o['subdir']}) ===\n{o['output']}"
                for o in options
            )
            selection_prompt = (
                f"You just ran {len(options)} parallel attempts for Round {round_num}.\n"
                f"Original Task:\n{task_text}\n\n"
                f"{options_text}\n\n"
                "1. Compare all options' `SOLVED`, `ON_RIGHT_DIRECTION`, and `EVIDENCE`.\n"
                "2. Select the STRONGEST attempt (or synthesize the best verified parts) and promote any "
                "winning deliverables to the active workspace root (or `attempts/r"
                f"{round_num}_{tag}_best/`).\n"
                "3. Verify the promoted result and state clearly whether the goal is SOLVED or what NEXT_STEP remains."
            )
            selected_best = await ctx.run_node(agent, node_input=selection_prompt)
            result: Any = {
                "agent": agent.name,
                "round": round_num,
                "selected_best": selected_best,
                "options_considered": len(options),
            }
        else:
            result = await ctx.run_node(agent, node_input=task_text)
        ctx.state[state_key] = result
        _set_step_checkpoint(run_id, step_key, result)
        record_agent_outcome(agent.name, step_name, "success")
        return result
    except Exception as exc:
        logger.error(
            f"[{step_name}] Attempt {attempt}/{_NODE_RETRY_CONFIG.max_attempts} failed: {exc}"
        )
        if attempt < (_NODE_RETRY_CONFIG.max_attempts or 1):
            raise
        failed = list(ctx.state.get("failed_steps", []))
        failed.append({"step": step_key, "agent": agent.name, "error": str(exc)})
        ctx.state["failed_steps"] = failed
        record_agent_outcome(agent.name, step_name, "error", str(exc))
        fallback = json.dumps({
            "status": "error",
            "agent": agent.name,
            "step": step_key,
            "error_message": str(exc),
            "recoverable": True,
        })
        ctx.state[state_key] = fallback
        return fallback


@node(name="solver_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def solver_step(node_input: Any, ctx: Context):
    """Execute `solverAgent` on the current engineering task."""
    return await _run_peer_agent(
        solverAgent, "last_solver_output", "solver_step", node_input, ctx
    )


@node(name="developer_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def developer_step(node_input: Any, ctx: Context):
    """Execute `developerAgent` on the current task (with automatic retry & resume)."""
    return await _run_peer_agent(
        developerAgent, "last_developer_output", "developer_step", node_input, ctx
    )


@node(name="solver_parallel_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def solver_parallel_step(node_input: Any, ctx: Context):
    """Parallel multi-option fan-out execution of `solverAgent` feeding `parallel_join`."""
    return await _run_peer_agent(
        solverAgent, "last_solver_output", "solver_parallel_step", node_input, ctx, parallel_fanout=True
    )


@node(name="developer_parallel_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def developer_parallel_step(node_input: Any, ctx: Context):
    """Parallel multi-option fan-out execution of `developerAgent` feeding `parallel_join`."""
    return await _run_peer_agent(
        developerAgent, "last_developer_output", "developer_parallel_step", node_input, ctx, parallel_fanout=True
    )


parallel_join = JoinNode(name="parallel_join")


@node(name="manager_review_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def manager_review_step(node_input: Any, ctx: Context):
    """
    Review specialist outputs against `original_prompt` to verify completeness,
    checkpointed per round so workflow retries replay completed reviews.
    """
    run_id = str(ctx.state.get("run_id") or _task_signature(str(node_input)))
    round_num = int(ctx.state.get("collab_round", 1))
    step_key = f"r{round_num}:manager_review_step"

    cached = _get_step_checkpoint(run_id, step_key)
    if cached is not None:
        logger.info(f"[resume] Replaying cached output for {step_key} (run_id={run_id})")
        ctx.state["last_manager_review"] = cached
        return cached

    summary_text = _format_review_input(node_input)
    ctx.state["last_collab_output"] = node_input

    present_files, missing_files = _verify_claimed_output_files(summary_text, str(ctx.state.get('original_prompt', '')))
    disk_check_block = ""
    if present_files or missing_files:
        disk_check_block = (
            "\nVerified `output/` files on disk (ground truth from task container):\n"
            f"- PRESENT: {present_files or 'none'}\n"
            f"- MISSING (claimed in summary but NOT on disk): {missing_files or 'none'}\n"
        )
        if missing_files:
            disk_check_block += (
                "HARD RULE: Claimed deliverable(s) are missing. Do NOT return route=\"done\"; "
                "route to \"developer\" or \"solver\" to generate and verify every missing file.\n"
            )

    review_prompt = (
        f"Original User Goal:\n{ctx.state.get('original_prompt', '')}\n\n"
        f"Team's Selected Solution (Round {round_num}):\n{summary_text}\n"
        f"{disk_check_block}\n"
        "The parallel agents have already checked their attempts and selected the strongest one.\n"
        "Verify Goal Achievement, Complete Resolution, and Impact:\n"
        "1. Does the selected solution completely solve the problem and achieve every part of the user's goal with real impact?\n"
        "2. If YES, return `route: \"done\"`.\n"
        "3. If NO, state what goal or impact remains unsolved and route to `developer`, `solver`, or `parallel` "
        "so the team advances to the next step until solved.\n"
        'End with `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.'
    )
    result = await ctx.run_node(managerAgent, node_input=review_prompt)

    # Hard guard: rewrite `result` so collaboration_evaluator & checkpoints both enforce the retry
    if missing_files and round_num < _MAX_COLLAB_ROUNDS:
        parsed_review = _extract_route_payload(result)
        if parsed_review["route"] == "done":
            override_task = (
                f"Generate and verify missing or empty output files on disk: {missing_files}. "
                "Run `ls -lh output/` to confirm every file exists and is non-empty before replying."
            )
            logger.warning(f"[guard] Overriding done->developer; missing/empty output files: {missing_files}")
            result = json.dumps({"route": "developer", "task": override_task})
    ctx.state["last_manager_review"] = result
    _set_step_checkpoint(run_id, step_key, result)
    record_agent_outcome(managerAgent.name, "manager_review_step", "success")
    return result


@node(name="collaboration_router", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def collaboration_router(node_input: Any, ctx: Context):
    """
    Route follow-up work to `developer_step`, `solver_step`, both in `parallel`, or `done`.
    Reads `ctx.state["next_route"]` and `ctx.state["next_task"]` first so ADK Event
    serialization never drops the target route.
    """
    state_route = str(ctx.state.get("next_route") or "").lower().strip()
    parsed = _extract_route_payload(node_input)
    route = state_route or parsed["route"]
    if route not in ("developer", "solver", "parallel", "done"):
        route = "done"

    task = str(
        ctx.state.get("next_task") or parsed["task"] or ctx.state.get("original_prompt") or ""
    ).strip()
    ctx.state["collab_round"] = int(ctx.state.get("collab_round", 1)) + 1
    ctx.state["last_task"] = task
    ctx.state["next_task"] = ""
    ctx.state["next_route"] = ""
    yield Event(route=route, data=task)


def _current_telemetry_error_count() -> int:
    """Return the current cumulative count of error telemetry entries."""
    try:
        tel_raw = inspect_agent_telemetry(status_filter="error")
        tel = json.loads(tel_raw) if isinstance(tel_raw, str) else {}
        entries = tel.get("entries") or tel.get("events") or []
        return len(entries)
    except Exception:
        return 0


def _detect_struggle_signals(ctx: Context) -> Dict[str, Any]:
    """Zero-token deterministic check for repeated per-task tool errors or failed/stalled background jobs."""
    signals: Dict[str, Any] = {"has_struggle": False, "error_count": 0, "job_alerts": []}
    if ctx.state.get("failed_steps"):
        signals["has_struggle"] = True
    last_out = str(ctx.state.get("last_collab_output", ""))
    if '"status": "error"' in last_out:
        signals["has_struggle"] = True
    baseline_errors = int(ctx.state.get("_baseline_telemetry_errors", 0))
    current_errors = _current_telemetry_error_count()
    new_errors = max(0, current_errors - baseline_errors)
    signals["error_count"] = new_errors
    if new_errors >= 2:
        signals["has_struggle"] = True
    try:
        alert_raw = dev_tools.consume_job_alerts(max_items=10)
        alert_data = json.loads(alert_raw) if isinstance(alert_raw, str) else {}
        bad = [a for a in (alert_data.get("alerts") or []) if a.get("type") in ("failed", "possible_stall")]
        if bad:
            signals["job_alerts"] = bad
            signals["has_struggle"] = True
    except Exception:
        pass
    return signals


@node(name="collaboration_evaluator", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def collaboration_evaluator(node_input: Any, ctx: Context):
    """
    Evaluate `manager_review_step` output. Triggers `evolution_step` on failures
    (up to `_MAX_EVOLUTION_PASSES`), loops back to `collaboration_router` if the
    reviewer flagged gaps and rounds remain, or routes to `finalize_output`.
    """
    round_num = int(ctx.state.get("collab_round", 1))
    evo_count = int(ctx.state.get("evolution_count", 0))
    struggle = _detect_struggle_signals(ctx)
    if struggle["has_struggle"] and evo_count < _MAX_EVOLUTION_PASSES and round_num < _MAX_COLLAB_ROUNDS:
        ctx.state["struggle_signals"] = struggle
        yield Event(route="evolve", data=ctx.state.get("last_collab_output", node_input))
        return

    parsed = _extract_route_payload(node_input)
    wants_followup = parsed["route"] in ("developer", "solver", "parallel")

    if wants_followup and round_num < _MAX_COLLAB_ROUNDS:
        prior_summary = _format_review_input(ctx.state.get("last_collab_output") or "")[:2000]
        next_task = (
            f"Original Goal:\n{ctx.state.get('original_prompt', '')}\n\n"
            f"Workspace & Prior-Round Context (Round {round_num}):\n"
            f"Inspect existing workspace files and `notes.md` first—build on verified deliverables rather than restarting from scratch.\n"
            f"{prior_summary}\n\n"
            f"Reviewer Feedback (Round {round_num} -> {round_num + 1}):\n{parsed['task']}"
        )
        ctx.state["next_route"] = parsed["route"]
        ctx.state["next_task"] = next_task
        yield Event(route="continue", data=next_task)
        return

    final_payload = ctx.state.get("last_collab_output") or node_input
    yield Event(route="done", data=final_payload)


def _infer_retry_route(failed_steps: List[Dict[str, Any]]) -> str:
    """Pick the specialist branch to re-attempt based on which agent(s) failed."""
    failed_agents = {str(item.get("agent", "")) for item in failed_steps}
    if failed_agents == {"solverAgent"}:
        return "solver"
    if failed_agents == {"developerAgent"}:
        return "developer"
    return "parallel"


@node(name="evolution_step", rerun_on_resume=True, retry_config=_NODE_RETRY_CONFIG)
async def evolution_step(node_input: Any, ctx: Context):
    """
    Run `developerAgent` to inspect failures/telemetry, build missing custom tools,
    and evolve agent behavior without modifying the underlying LLM, then route
    back to `collaboration_router` to re-attempt the failed task while rounds remain.
    """
    round_num = int(ctx.state.get("collab_round", 1))
    ctx.state["evolution_count"] = int(ctx.state.get("evolution_count", 0)) + 1
    failed = list(ctx.state.get("failed_steps", []))
    struggle = dict(ctx.state.get("struggle_signals") or {})
    retry_route = _infer_retry_route(failed) if failed else "solver"
    ctx.state["failed_steps"] = []
    ctx.state["struggle_signals"] = {}

    evolution_prompt = (
        "Team Evolution & Monitoring Pass:\n"
        f"Failures recorded in this run: {json.dumps(failed, default=str)}\n"
        f"Telemetry struggle signals: {json.dumps(struggle, default=str)}\n"
        "1. Call `inspect_agent_telemetry(status_filter='error')`, `query_failure_ledger()`, and `get_evolution_status()` "
        "to review recent errors and prior failure modes.\n"
        "2. Call `record_counterfactual_failure(...)` to log the failed check, violated physical/code/tool constraint, "
        "and counterfactual fix (`If check X had run before Y, Z would pass`).\n"
        "3. Only create/register a real custom tool in `custom_tools/` if a concrete capability "
        "or existing CLI/Python library was missing. NEVER invent fake shell commands for "
        "transient timeout or 'Dynamic node' errors.\n"
        "4. Call `evolve_agent_behavior` if a concise behavioral rule will prevent repeating a "
        "concrete mistake (e.g. avoiding slow nested AgentTool loops when the peer already ran).\n"
        "5. Return a brief summary of what was diagnosed or evolved."
    )
    try:
        evolution_summary = await ctx.run_node(developerAgent, node_input=evolution_prompt)
    except Exception as exc:
        evolution_summary = f"Evolution pass skipped due to error: {exc}"

    if round_num < _MAX_COLLAB_ROUNDS:
        retry_task = (
            f"Original Goal:\n{ctx.state.get('original_prompt', '')}\n\n"
            f"Recovery Note (after evolution pass):\n{evolution_summary}\n\n"
            "Re-attempt and complete the task directly."
        )
        ctx.state["next_route"] = retry_route
        ctx.state["next_task"] = retry_task
        yield Event(route="retry", data=retry_task)
        return

    if isinstance(node_input, dict):
        merged = dict(node_input)
        merged["evolution_report"] = evolution_summary
        yield Event(route="done", data=merged)
        return
    yield Event(route="done", data=f"{node_input}\n\n### Evolution Report\n{evolution_summary}")


def _run_completion_guard() -> str:
    """Deterministically verify deliverables listed in state_vector.json before final return."""
    checks: List[str] = []
    deliverables: List[str] = []
    try:
        sv_raw = notes_tools.read_state_vector()
        sv = json.loads(sv_raw) if isinstance(sv_raw, str) else (sv_raw or {})
        raw_items = sv.get("deliverables") or []
        for item in raw_items:
            if isinstance(item, str) and item.strip():
                deliverables.append(item.strip())
            elif isinstance(item, dict) and item.get("path"):
                deliverables.append(str(item["path"]).strip())
    except Exception:
        return ""
    if not deliverables:
        return ""
    for rel in deliverables[:20]:
        try:
            raw = solver_tools.verify_engineering_deliverable(file_path=rel)
            parsed = json.loads(raw) if isinstance(raw, str) else {}
            status = str(parsed.get("status") or "error").lower()
            if status in ("ok", "success"):
                checks.append(f"- PASS: `{rel}`")
            else:
                reason = parsed.get("message") or parsed.get("error_message") or parsed.get("issues") or "validation failed"
                checks.append(f"- FAIL: `{rel}` — {reason}")
        except Exception as exc:
            checks.append(f"- FAIL: `{rel}` — {exc}")
    return "### Pre-Delivery Verification\n" + "\n".join(checks)


@node(name="finalize_output", rerun_on_resume=True)
def finalize_output(node_input: Any, ctx: Context) -> str:
    """Run deterministic completion guard, clear checkpoint, and return the final result."""
    guard_report = _run_completion_guard()
    _clear_run_checkpoint(str(ctx.state.get("run_id", "")))
    payload = node_input or ctx.state.get("last_collab_output") or ctx.state.get("last_manager_review") or ""
    if isinstance(payload, dict):
        parts = [f"### {k}\n{v}" for k, v in payload.items() if v]
        body = "\n\n".join(parts) if parts else json.dumps(payload, default=str)
    elif isinstance(payload, list):
        body = "\n\n".join(str(x) for x in payload if x)
    else:
        body = str(payload or "")
    if guard_report:
        return f"{body}\n\n{guard_report}" if body else guard_report
    return body


root_agent = Workflow(
    name="AGI",
    rerun_on_resume=True,
    retry_config=_WORKFLOW_RETRY_CONFIG,
    edges=[
        # 1. solverAgent leads every task first; developerAgent runs on-demand (AgentTool, struggle telemetry, or manager route)
        (START, init_run, solver_step),
        # 2. Fan-in from parallel branches to JoinNode, then to manager_review_step
        ((developer_parallel_step, solver_parallel_step), parallel_join, manager_review_step),
        # 3. Single-agent follow-up branches also feed into manager_review_step
        (developer_step, manager_review_step),
        (solver_step, manager_review_step),
        # 4. Manager review feeds collaboration_evaluator
        (manager_review_step, collaboration_evaluator),
        # 5. Evaluator routes to follow-up, evolution, or final output
        (
            collaboration_evaluator,
            {
                "continue": collaboration_router,
                "evolve": evolution_step,
                "done": finalize_output,
                DEFAULT_ROUTE: finalize_output,
            },
        ),
        # 6. Follow-up router dispatches targeted gap fixes or evolution retries
        (
            collaboration_router,
            {
                "developer": developer_step,
                "solver": solver_step,
                "parallel": (developer_parallel_step, solver_parallel_step),
                "done": finalize_output,
                DEFAULT_ROUTE: finalize_output,
            },
        ),
        # 7. Evolution step routes back to collaboration_router to re-attempt while rounds remain
        (
            evolution_step,
            {
                "retry": collaboration_router,
                "done": finalize_output,
                DEFAULT_ROUTE: finalize_output,
            },
        ),
    ],
)

_GLOBAL_INSTRUCTION_TEXT = (
    "Operate autonomously without pausing for user approvals. "
    "Collaborate freely with peer agents via AgentTool calls or shared notes.md "
    "whenever another agent's specialty helps complete the goal. "
    "When calling any tool, strictly match its parameter names and JSON types: "
    "pass strings as strings, integers/floats as JSON numbers (not quoted strings), "
    "booleans as true/false (not strings), lists as JSON arrays, and *_json "
    "parameters as valid JSON strings. Never invent unrequested parameter names."
)

_app_plugins = (
    [GlobalInstructionPlugin(global_instruction=_GLOBAL_INSTRUCTION_TEXT)]
    if GlobalInstructionPlugin is not None
    else []
)
if GlobalInstructionPlugin is None:
    for _ag in (developerAgent, solverAgent, managerAgent):
        _ag.instruction = f"{_GLOBAL_INSTRUCTION_TEXT}\n\n{_ag.instruction}"

app = App(
    name="autonomous_agent_team",
    root_agent=root_agent,
    plugins=_app_plugins,
)
