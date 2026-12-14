from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("agent.notes_tools")

_LOCK = threading.RLock()


def _resolve_base_path() -> Path:
    try:
        from team.config import BASE_PATH  # type: ignore

        if BASE_PATH:
            return Path(BASE_PATH).resolve()
    except ImportError:
        pass

    env_base = os.environ.get("BASE_PATH") or os.environ.get("NOTES_BASE_PATH")
    if env_base:
        return Path(env_base).resolve()

    return Path.cwd().resolve()


_BASE_PATH = _resolve_base_path()
_NOTES_DIR = (_BASE_PATH / "notes").resolve()


def _safe_agent_dir(agent_name: str) -> Path:
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", agent_name.strip() or "agent")
    agent_dir = (_NOTES_DIR / clean).resolve()
    if not agent_dir.is_relative_to(_NOTES_DIR):
        raise ValueError(f"Invalid agent name '{agent_name}'.")
    agent_dir.mkdir(parents=True, exist_ok=True)
    return agent_dir


def _agent_notes_file(agent_name: str) -> Path:
    notes_file = _safe_agent_dir(agent_name) / "notes.md"
    if not notes_file.exists():
        notes_file.write_text(f"# {agent_name} Work Notes\n\n", encoding="utf-8")
    return notes_file


def set_notes_base_path(new_base_path: str) -> str:
    """Update the base directory for storing per-agent Markdown notes at runtime."""
    global _BASE_PATH, _NOTES_DIR
    with _LOCK:
        remote = False
        try:
            import taskbridge_adapter
            remote = taskbridge_adapter.get_active_session()[0] is not None
        except Exception:
            remote = False

        if remote:
            _BASE_PATH = Path(new_base_path)
            _NOTES_DIR = (Path(tempfile.gettempdir()) / "ple_notes").resolve()
            _NOTES_DIR.mkdir(parents=True, exist_ok=True)
            return f"Notes base directory set to {_NOTES_DIR} (remote workspace={new_base_path})"

        _BASE_PATH = Path(new_base_path).resolve()
        _NOTES_DIR = (_BASE_PATH / "notes").resolve()
        try:
            _NOTES_DIR.mkdir(parents=True, exist_ok=True)
        except OSError:
            _NOTES_DIR = (Path(tempfile.gettempdir()) / "ple_notes").resolve()
            _NOTES_DIR.mkdir(parents=True, exist_ok=True)
        return f"Notes base directory set to {_NOTES_DIR}"


def write_note(
    agent_name: str,
    title: str,
    content: str,
    task_id: str = "",
    tags: Optional[List[str]] = None,
    status: str = "completed",
) -> str:
    """Append a structured Markdown entry to `<agent_name>/notes.md`."""
    try:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        tag_str = ", ".join(t.strip() for t in (tags or []) if t.strip())
        meta_parts = [f"**Timestamp:** {now}", f"**Status:** {status.strip()}"]
        if task_id.strip():
            meta_parts.append(f"**Task:** `{task_id.strip()}`")
        if tag_str:
            meta_parts.append(f"**Tags:** {tag_str}")

        section = (
            f"## {title.strip()}\n"
            f"- {' | '.join(meta_parts)}\n\n"
            f"{content.strip()}\n\n---\n\n"
        )

        with _LOCK:
            notes_file = _agent_notes_file(agent_name)
            with notes_file.open("a", encoding="utf-8") as f:
                f.write(section)

        logger.info(f"[{agent_name}] Appended note '{title.strip()}' to {notes_file}")
        return f"Saved Markdown note '{title.strip()}' in {notes_file}."
    except Exception as exc:
        logger.error(f"Failed to write note for {agent_name}: {exc}")
        return f"Error writing note: {exc}"


def read_agent_notes(agent_name: str, tail_lines: int = 120) -> str:
    """Read the Markdown notes (`notes.md`) written by a specific agent."""
    try:
        with _LOCK:
            notes_file = _agent_notes_file(agent_name)
            text = notes_file.read_text(encoding="utf-8")

        lines = text.splitlines()
        if tail_lines > 0 and len(lines) > tail_lines:
            lines = ["...(older notes truncated)..."] + lines[-tail_lines:]
        return "\n".join(lines)
    except Exception as exc:
        return f"Error reading notes for {agent_name}: {exc}"


def read_all_team_notes(tail_lines_per_agent: int = 80) -> str:
    """Read recent Markdown notes across all agents' `notes.md` files."""
    with _LOCK:
        _NOTES_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(_NOTES_DIR.glob("*/notes.md"))

    if not files:
        return "No agent notes recorded yet."

    chunks: List[str] = []
    for f in files:
        agent = f.parent.name
        chunks.append(read_agent_notes(agent, tail_lines=tail_lines_per_agent))
    return "\n\n".join(chunks)


def upsert_note(
    agent_name: str,
    title: str,
    content: str,
    task_id: str = "",
    tags: Optional[List[str]] = None,
    status: str = "completed",
) -> str:
    """Replace an existing `## <title>` section in `<agent_name>/notes.md`, or append if new."""
    try:
        clean_title = title.strip()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        tag_str = ", ".join(t.strip() for t in (tags or []) if t.strip())
        meta_parts = [f"**Timestamp:** {now}", f"**Status:** {status.strip()}"]
        if task_id.strip():
            meta_parts.append(f"**Task:** `{task_id.strip()}`")
        if tag_str:
            meta_parts.append(f"**Tags:** {tag_str}")

        new_section = (
            f"## {clean_title}\n"
            f"- {' | '.join(meta_parts)}\n\n"
            f"{content.strip()}\n\n---"
        )

        with _LOCK:
            notes_file = _agent_notes_file(agent_name)
            text = notes_file.read_text(encoding="utf-8")
            pattern = re.compile(
                rf"^## {re.escape(clean_title)}\n.*?(?=\n## |\Z)",
                flags=re.MULTILINE | re.DOTALL,
            )
            if pattern.search(text):
                updated = pattern.sub(lambda _: new_section + "\n", text, count=1)
                action = "Updated"
            else:
                sep = "" if text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
                updated = text + sep + new_section + "\n\n"
                action = "Saved"
            notes_file.write_text(updated, encoding="utf-8")

        logger.info(f"[{agent_name}] {action} note '{clean_title}' in {notes_file}")
        return f"{action} Markdown note '{clean_title}' in {notes_file}."
    except Exception as exc:
        logger.error(f"Failed to upsert note for {agent_name}: {exc}")
        return f"Error upserting note: {exc}"


def search_notes(
    query: str, agent_name: str = "", max_matches: int = 10, max_chars: int = 8000
) -> str:
    """Search across one agent's `notes.md` or all agents' `notes.md` files (capped)."""
    needle = query.strip().lower()
    if not needle:
        return "Search query cannot be empty."

    with _LOCK:
        _NOTES_DIR.mkdir(parents=True, exist_ok=True)
        files = (
            [_agent_notes_file(agent_name)]
            if agent_name.strip()
            else sorted(_NOTES_DIR.glob("*/notes.md"))
        )

    matches: List[str] = []
    total_chars = 0
    for f in files:
        if not f.exists():
            continue
        sections = f.read_text(encoding="utf-8").split("\n## ")
        for sec in reversed(sections[1:]):
            if needle in sec.lower():
                entry = f"[{f.parent.name}/notes.md]\n## {sec.strip()}"
                if matches and total_chars + len(entry) > max_chars:
                    matches.append("...[additional matches truncated; refine query]...")
                    return "\n\n".join(matches)
                matches.append(entry[:max_chars])
                total_chars += len(matches[-1])
                if len(matches) >= max_matches:
                    return "\n\n".join(matches)

    return "\n\n".join(matches) if matches else f"No notes matching '{query}'."




def _state_vector_file() -> Path:
    return _NOTES_DIR / "state_vector.json"


def _load_state_vector() -> Dict[str, Any]:
    path = _state_vector_file()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {
        "governing_codes": [],
        "verified_quantities": {},
        "deliverable_checks": {},
        "open_gaps": [],
        "summary": "",
        "last_updated_by": "",
        "updated_at": "",
    }


def get_engineering_state() -> str:
    """Read the compact shared `state_vector.json` (codes, quantities, deliverables, gaps)."""
    with _LOCK:
        return json.dumps({"status": "success", "state": _load_state_vector()}, indent=2)


def update_engineering_state(
    agent_name: str,
    governing_codes_json: str = "[]",
    verified_quantities_json: str = "{}",
    deliverable_checks_json: str = "{}",
    open_gaps_json: str = "[]",
    summary: str = "",
) -> str:
    """
    Merge structured engineering state abstractions into `state_vector.json` so
    long-horizon tasks stay compact and auditable across rounds.
    """
    try:
        codes = json.loads(governing_codes_json or "[]")
        quantities = json.loads(verified_quantities_json or "{}")
        checks = json.loads(deliverable_checks_json or "{}")
        gaps = json.loads(open_gaps_json or "[]")
        if not isinstance(codes, list) or not isinstance(quantities, dict) or not isinstance(checks, dict) or not isinstance(gaps, list):
            return json.dumps({"status": "error", "error_message": "Invalid JSON container types for engineering state."})
    except json.JSONDecodeError as exc:
        return json.dumps({"status": "error", "error_message": f"Invalid JSON input: {exc}"})

    with _LOCK:
        _NOTES_DIR.mkdir(parents=True, exist_ok=True)
        state = _load_state_vector()
        existing_codes = list(state.get("governing_codes") or [])
        for c in codes:
            if c not in existing_codes:
                existing_codes.append(c)
        state["governing_codes"] = existing_codes
        state.setdefault("verified_quantities", {}).update(quantities)
        state.setdefault("deliverable_checks", {}).update(checks)
        state["open_gaps"] = gaps
        if summary.strip():
            state["summary"] = summary.strip()
        state["last_updated_by"] = agent_name.strip()
        state["updated_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        _state_vector_file().write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

    return json.dumps({"status": "success", "state": state}, indent=2)


def build_agent_note_tools(agent_name: str) -> List[Callable[..., str]]:
    """Create lightweight, pre-bound `notes.md` tools for a specific agent."""

    def write_my_note(
        title: str,
        content: str,
        task_id: str = "",
        tags: Optional[List[str]] = None,
    ) -> str:
        """Write a Markdown entry to your own `notes.md` file."""
        return write_note(
            agent_name=agent_name,
            title=title,
            content=content,
            task_id=task_id,
            tags=tags,
        )

    def read_my_notes(tail_lines: int = 120) -> str:
        """Read your own `notes.md` file."""
        return read_agent_notes(agent_name=agent_name, tail_lines=tail_lines)

    def upsert_my_note(
        title: str,
        content: str,
        task_id: str = "",
        tags: Optional[List[str]] = None,
    ) -> str:
        """Create or update a `## <title>` entry in your `notes.md` in-place."""
        return upsert_note(
            agent_name=agent_name,
            title=title,
            content=content,
            task_id=task_id,
            tags=tags,
        )

    def read_teammate_notes(teammate_name: str = "") -> str:
        """Read another agent's `notes.md` (or leave empty to read all team notes)."""
        if teammate_name.strip():
            return read_agent_notes(agent_name=teammate_name.strip())
        return read_all_team_notes()

    def update_my_engineering_state(
        governing_codes_json: str = "[]",
        verified_quantities_json: str = "{}",
        deliverable_checks_json: str = "{}",
        open_gaps_json: str = "[]",
        summary: str = "",
    ) -> str:
        """Update the shared compact `state_vector.json` with verified codes, quantities, checks, and open gaps."""
        return update_engineering_state(
            agent_name=agent_name,
            governing_codes_json=governing_codes_json,
            verified_quantities_json=verified_quantities_json,
            deliverable_checks_json=deliverable_checks_json,
            open_gaps_json=open_gaps_json,
            summary=summary,
        )

    return [
        write_my_note,
        upsert_my_note,
        read_my_notes,
        read_teammate_notes,
        search_notes,
        get_engineering_state,
        update_my_engineering_state,
    ]