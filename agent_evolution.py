"""
Self-Evolution & Telemetry Monitoring for ADK Multi-Agent Teams.

Keeps the underlying LLM untouched while allowing agents to evolve over time:
1. Monitors every tool call and agent step across all agents for success/failure
   in `.agent_state/agent_telemetry.jsonl`.
2. Persists evolved behavioral rules (instruction addenda + version history) in
   `.agent_state/evolution_state.json` and applies them live to `Agent.instruction`.
3. Exposes monitoring & evolution tools for `developerAgent` so it can diagnose
   failures, build/attach custom tools (`custom_tools/`), and refine agent behavior.
"""

from __future__ import annotations

from datetime import datetime, timezone
import tempfile
import json
import logging
import os
from pathlib import Path
import threading
from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import Field

logger = logging.getLogger("agent.evolution")

_LOCK = threading.RLock()
_EVOLUTION_MARKER = "\n\n[EVOLVED BEHAVIORAL RULES]"

_AGENT_REGISTRY_REF: Dict[str, Any] = {}
_BASE_INSTRUCTIONS: Dict[str, str] = {}


AgentName = Literal["developerAgent", "solverAgent", "managerAgent"]


def _resolve_state_dir() -> Path:
    base = os.environ.get("BASE_PATH") or os.getcwd()
    candidates = [
        (Path(base).resolve() / ".agent_state").resolve(),
        (Path.home() / ".agent_state").resolve(),
        (Path(tempfile.gettempdir()) / ".agent_state").resolve(),
    ]
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            return cand
        except OSError:
            continue
    return (Path(tempfile.gettempdir()) / ".agent_state").resolve()


def _telemetry_file() -> Path:
    return _resolve_state_dir() / "agent_telemetry.jsonl"


def _evolution_file() -> Path:
    return _resolve_state_dir() / "evolution_state.json"


def _failure_ledger_file() -> Path:
    return _resolve_state_dir() / "failure_ledger.jsonl"


def register_agent_registry(agent_registry: Dict[str, Any]) -> None:
    """Bind the live `_AGENT_REGISTRY` and snapshot each agent's base instruction."""
    global _AGENT_REGISTRY_REF
    _AGENT_REGISTRY_REF = agent_registry
    for name, agent in agent_registry.items():
        if name not in _BASE_INSTRUCTIONS:
            raw = str(getattr(agent, "instruction", "") or "")
            _BASE_INSTRUCTIONS[name] = raw.split(_EVOLUTION_MARKER, 1)[0]


def _load_evolution_state() -> Dict[str, Any]:
    path = _evolution_file()
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Failed to read evolution state: {exc}")
    return {"agents": {}}


def _save_evolution_state(state: Dict[str, Any]) -> None:
    path = _evolution_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _render_agent_instruction(agent_name: str, rules: List[str]) -> None:
    agent = _AGENT_REGISTRY_REF.get(agent_name)
    if agent is None:
        return
    base = _BASE_INSTRUCTIONS.get(
        agent_name, str(getattr(agent, "instruction", "") or "").split(_EVOLUTION_MARKER, 1)[0]
    )
    if not rules:
        agent.instruction = base
        return
    formatted = "\n".join(f"- {r}" for r in rules)
    agent.instruction = f"{base}{_EVOLUTION_MARKER}\n{formatted}"


def apply_persisted_evolutions(agent_registry: Dict[str, Any]) -> Dict[str, Any]:
    """Snapshot base instructions and apply all persisted behavioral evolutions on startup."""
    with _LOCK:
        register_agent_registry(agent_registry)
        state = _load_evolution_state()
        applied: Dict[str, int] = {}
        for agent_name, info in state.get("agents", {}).items():
            rules = list(info.get("rules", []))
            if agent_name in agent_registry and rules:
                _render_agent_instruction(agent_name, rules)
                applied[agent_name] = len(rules)
        return {"status": "success", "applied_rules": applied}


# ---------------------------------------------------------------------------
# Telemetry Recording (Tool & Agent Success / Failure Monitoring)
# ---------------------------------------------------------------------------


def _extract_outcome(response: Any) -> tuple[str, str]:
    """Return `(status, error_message)` from a tool response."""
    if isinstance(response, dict):
        st = str(response.get("status", "success")).lower()
        if st in ("error", "failed", "failure"):
            err = str(
                response.get("error_message")
                or response.get("error")
                or "Tool returned error status."
            )
            return "error", err[:500]
        return "success", ""

    if isinstance(response, str):
        stripped = response.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return _extract_outcome(parsed)
            except json.JSONDecodeError:
                pass
    return "success", ""


def record_telemetry_event(
    event_type: str,
    agent_name: str,
    target_name: str,
    status: str,
    error_message: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Append a structured success/failure telemetry event to `agent_telemetry.jsonl`."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "event_type": event_type,
        "agent": agent_name,
        "target": target_name,
        "status": status,
        "error": error_message,
        "details": details or {},
    }
    try:
        with _LOCK:
            path = _telemetry_file()
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
    except Exception as exc:
        logger.warning(f"Failed to write telemetry event: {exc}")


def record_agent_outcome(
    agent_name: str,
    step_name: str,
    status: str,
    error_message: str = "",
) -> None:
    """Record a high-level agent step outcome (success or error)."""
    record_telemetry_event(
        event_type="agent_step",
        agent_name=agent_name,
        target_name=step_name,
        status=status,
        error_message=error_message,
    )


def telemetry_after_tool_callback(
    tool: Any,
    args: Dict[str, Any],
    tool_context: Any,
    tool_response: Any,
) -> Optional[Dict[str, Any]]:
    """
    ADK `after_tool_callback` that monitors every tool call across all agents
    and logs success/failure telemetry without altering the tool response.
    """
    agent_name = str(getattr(tool_context, "agent_name", "") or "unknown_agent")
    tool_name = str(getattr(tool, "name", getattr(tool, "__name__", "unknown_tool")))
    status, err_msg = _extract_outcome(tool_response)
    record_telemetry_event(
        event_type="tool_call",
        agent_name=agent_name,
        target_name=tool_name,
        status=status,
        error_message=err_msg,
        details={"arg_keys": sorted(list((args or {}).keys()))},
    )
    return None


# ---------------------------------------------------------------------------
# DeveloperAgent Monitoring & Evolution Tools
# ---------------------------------------------------------------------------


def inspect_agent_telemetry(
    agent_name: Literal["", "developerAgent", "solverAgent", "managerAgent"] = "",
    status_filter: Literal["", "success", "error"] = "",
    limit: Annotated[int, Field(ge=1, le=200)] = 50,
) -> str:
    """
    Inspect recent success/failure telemetry across all agents and tools so
    `developerAgent` can diagnose recurring errors, missing tools, or bottlenecks.
    """
    path = _telemetry_file()
    if not path.is_file():
        return json.dumps({
            "status": "success",
            "total_events": 0,
            "summary": {},
            "events": [],
        })

    rows: List[Dict[str, Any]] = []
    with _LOCK:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if agent_name.strip():
        rows = [r for r in rows if r.get("agent") == agent_name.strip()]
    if status_filter.strip():
        sf = status_filter.strip().lower()
        rows = [r for r in rows if str(r.get("status", "")).lower() == sf]

    summary: Dict[str, Dict[str, int]] = {}
    for r in rows:
        ag = r.get("agent", "unknown")
        bucket = summary.setdefault(ag, {"success": 0, "error": 0})
        if r.get("status") == "error":
            bucket["error"] += 1
        else:
            bucket["success"] += 1

    cap = max(1, min(int(limit), 200))
    return json.dumps({
        "status": "success",
        "total_matching_events": len(rows),
        "summary_by_agent": summary,
        "recent_events": rows[-cap:],
    })


def evolve_agent_behavior(
    agent_name: AgentName,
    behavior_rule: Annotated[str, Field(min_length=3, description="Concise actionable behavioral rule to append or replace.")],
    reason: str = "",
    replace_rule: str = "",
) -> str:
    """
    Evolve an agent's runtime behavior (`developerAgent`, `solverAgent`, or
    `managerAgent`) by adding or replacing a persisted behavioral rule in its
    instruction without modifying the underlying LLM.
    """
    clean_agent = agent_name.strip()
    clean_rule = behavior_rule.strip()
    if not clean_agent or not clean_rule:
        return json.dumps({
            "status": "error",
            "error_message": "Both `agent_name` and `behavior_rule` are required.",
        })
    if _AGENT_REGISTRY_REF and clean_agent not in _AGENT_REGISTRY_REF:
        return json.dumps({
            "status": "error",
            "error_message": f"Unknown agent '{clean_agent}'. Valid: {sorted(_AGENT_REGISTRY_REF.keys())}",
        })

    with _LOCK:
        state = _load_evolution_state()
        agents_map = state.setdefault("agents", {})
        entry = agents_map.setdefault(clean_agent, {"rules": [], "history": []})
        rules: List[str] = list(entry.get("rules", []))

        if replace_rule.strip() and replace_rule.strip() in rules:
            idx = rules.index(replace_rule.strip())
            rules[idx] = clean_rule
            action = "replaced"
        elif clean_rule not in rules:
            rules.append(clean_rule)
            action = "added"
        else:
            action = "unchanged"

        entry["rules"] = rules
        entry.setdefault("history", []).append({
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "action": action,
            "rule": clean_rule,
            "reason": reason.strip(),
        })
        _save_evolution_state(state)
        _render_agent_instruction(clean_agent, rules)

    record_telemetry_event(
        event_type="evolution",
        agent_name="developerAgent",
        target_name=clean_agent,
        status="success",
        details={"action": action, "rule": clean_rule, "reason": reason.strip()},
    )
    return json.dumps({
        "status": "success",
        "agent": clean_agent,
        "action": action,
        "active_rules_count": len(rules),
        "active_rules": rules,
    })


def rollback_agent_behavior(
    agent_name: AgentName,
    steps: Annotated[int, Field(ge=1, le=50)] = 1,
) -> str:
    """Remove the most recent `steps` evolved behavioral rules from an agent."""
    clean_agent = agent_name.strip()
    count = max(1, int(steps))
    with _LOCK:
        state = _load_evolution_state()
        entry = state.get("agents", {}).get(clean_agent)
        if not entry or not entry.get("rules"):
            return json.dumps({
                "status": "success",
                "agent": clean_agent,
                "message": "No evolved rules to roll back.",
                "active_rules": [],
            })
        rules = list(entry["rules"])
        removed = rules[-count:]
        rules = rules[:-count]
        entry["rules"] = rules
        entry.setdefault("history", []).append({
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "action": "rollback",
            "removed": removed,
        })
        _save_evolution_state(state)
        _render_agent_instruction(clean_agent, rules)

    return json.dumps({
        "status": "success",
        "agent": clean_agent,
        "removed_rules": removed,
        "active_rules": rules,
    })


def get_evolution_status(
    agent_name: Literal["", "developerAgent", "solverAgent", "managerAgent"] = "",
) -> str:
    """Return current evolved behavioral rules and attached tool counts per agent."""
    with _LOCK:
        state = _load_evolution_state()
        agents_data = state.get("agents", {})
        targets = (
            [agent_name.strip()]
            if agent_name.strip()
            else sorted(set(_AGENT_REGISTRY_REF.keys()) | set(agents_data.keys()))
        )
        report: Dict[str, Any] = {}
        for name in targets:
            ag = _AGENT_REGISTRY_REF.get(name)
            tools = list(getattr(ag, "tools", []) or []) if ag is not None else []
            ev = agents_data.get(name, {})
            report[name] = {
                "tool_count": len(tools),
                "evolved_rules": ev.get("rules", []),
                "history_count": len(ev.get("history", [])),
            }
    return json.dumps({"status": "success", "agents": report})


FailureCategory = Literal[
    "unit_conversion",
    "drawing_callout",
    "code_clause",
    "geometry_clash",
    "early_stop",
    "tool_error",
    "other",
]


def record_counterfactual_failure(
    agent_name: AgentName,
    step_name: Annotated[str, Field(min_length=1, description="Workflow step or check that failed.")],
    failed_check: Annotated[str, Field(min_length=1, description="What specifically failed or produced a wrong result.")],
    violated_constraint: Annotated[str, Field(min_length=1, description="Physical law, code clause, unit rule, or contract violated.")],
    counterfactual_fix: Annotated[str, Field(min_length=1, description="Counterfactual: what check/action would have prevented the failure.")],
    root_cause_category: FailureCategory = "other",
) -> str:
    """
    Append a structured counterfactual failure entry to `.agent_state/failure_ledger.jsonl`
    for root-cause recall and Stage 1 failure analysis.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "agent": agent_name.strip(),
        "step": step_name.strip(),
        "category": root_cause_category,
        "failed_check": failed_check.strip(),
        "violated_constraint": violated_constraint.strip(),
        "counterfactual_fix": counterfactual_fix.strip(),
    }
    try:
        with _LOCK:
            path = _failure_ledger_file()
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        return json.dumps({"status": "success", "recorded": entry, "ledger_file": str(path)})
    except Exception as exc:
        return json.dumps({"status": "error", "error_message": str(exc)})


def query_failure_ledger(
    agent_name: Literal["", "developerAgent", "solverAgent", "managerAgent"] = "",
    category: Literal["", "unit_conversion", "drawing_callout", "code_clause", "geometry_clash", "early_stop", "tool_error", "other"] = "",
    limit: Annotated[int, Field(ge=1, le=50)] = 10,
) -> str:
    """Query recent counterfactual failure entries from `.agent_state/failure_ledger.jsonl`."""
    path = _failure_ledger_file()
    if not path.is_file():
        return json.dumps({"status": "success", "count": 0, "entries": []})
    rows = []
    with _LOCK:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if agent_name and item.get("agent") != agent_name:
            continue
        if category and item.get("category") != category:
            continue
        rows.append(item)
        if len(rows) >= limit:
            break
    return json.dumps({"status": "success", "count": len(rows), "entries": rows})
