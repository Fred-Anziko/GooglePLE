import ast
import time
import regex as re
import uuid
import json
import os
import sys
import logging
import shlex
import taskbridge_adapter
import requests
import venv
from pathlib import Path
from typing import Annotated, List
from pydantic import Field
import git
from concurrent.futures import ThreadPoolExecutor
import shutil  # For directory operations like copying/deleting
import hashlib
import tempfile
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('developerAgent.tools')

MAX_SHELL_CHARS = int(os.environ.get("GEM_DEV_MAX_SHELL_CHARS", "8000"))
_HARNESS_DIR = Path(__file__).resolve().parent
_ALLOWED_HARNESS_SUBDIRS = ("workspace", "custom_tools", ".agent_state")
_SKIP_DIRS = {
}


def add_skip_dirs(*dirs: str) -> None:
    """Register additional directory names to exclude from recursive listings/searches."""
    for d in dirs:
        if d and str(d).strip():
            _SKIP_DIRS.add(str(d).strip())


_BG_JOBS: dict = {}


def _clip_head_tail(
    text: str, head: int = 2500, tail: int = 5500
) -> tuple[str, bool]:
    limit = head + tail
    if not text or len(text) <= limit:
        return text, False
    omitted = len(text) - limit
    clipped = (
        text[:head]
        + f"\n...[{omitted} chars omitted; see full_log_path]...\n"
        + text[-tail:]
    )
    return clipped, True


def _save_full_shell_log(command: str, stdout: str, stderr: str) -> str:
    try:
        state_dir = Path(base_path_str) / ".agent_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        log_path = state_dir / "last_shell.log"
        log_path.write_text(
            f"$ {command}\n\n=== STDOUT ===\n{stdout}\n\n=== STDERR ===\n{stderr}\n",
            encoding="utf-8",
        )
        return str(log_path)
    except Exception:
        return ""


def _resolve_initial_base_path() -> str:
    """
    Resolve the base path dynamically when it is not known beforehand.

    Resolution order:
    1. `team.config.BASE_PATH` if available and non-empty
    2. `BASE_PATH` environment variable if set
    3. Current working directory (`os.getcwd()`)
    """
    try:
        from team.config import BASE_PATH  # type: ignore
        if BASE_PATH:
            return str(Path(BASE_PATH).resolve())
    except ImportError:
        pass

    env_base = os.environ.get("BASE_PATH")
    if env_base:
        return str(Path(env_base).resolve())

    return str(Path.cwd().resolve())

def ensure_base_path_exists(base_path: str) -> bool:
    """
    Ensure the base directory exists.

    Args:
        base_path (str): The path to the base directory to ensure existence.
    """
    try:
        os.makedirs(Path(base_path), exist_ok=True)
        logger.info(f"Base path ensured: {base_path}")
        return True
    except OSError as exc:
        logger.warning(f"Base path not writable ({base_path}): {exc}")
        return False


def get_absolute_path(base_path: str, file_path: str) -> str:
    """
    Safely resolve `file_path` against `base_path` and prevent path traversal.

    - If `file_path` is empty or ".", returns the resolved `base_path`.
    - If `file_path` is relative, it is joined with `base_path` and resolved.
    - If `file_path` is already absolute, it is resolved and verified to stay
      within `base_path`.

    Raises:
        ValueError: If the resolved path escapes `base_path`.

    Returns:
        str: The resolved absolute path within `base_path`.
    """
    base = Path(base_path).resolve()
    raw = Path(file_path) if file_path else Path(".")
    candidate = raw.resolve() if raw.is_absolute() else (base / raw).resolve()

    if not candidate.is_relative_to(base):
        raise ValueError(
            f"Access denied: path '{file_path}' resolves to '{candidate}', "
            f"which is outside base path '{base}'."
        )

    logger.debug(f"Absolute path for {file_path} in {base_path}: {candidate}")
    return str(candidate)


def _get_venv_executable(executable_name: str, env_name: str = ".venv") -> Path:
    """Return the path to an executable inside the virtual environment (POSIX or Windows)."""
    env_dir = Path(base_path_str) / env_name
    bin_dir = env_dir / ("Scripts" if os.name == "nt" else "bin")
    exe_suffix = ".exe" if os.name == "nt" else ""
    return bin_dir / f"{executable_name}{exe_suffix}"

def _get_venv_python(env_name: str = ".venv") -> str:
    """Return the venv Python executable if it exists, otherwise `sys.executable`."""
    venv_python = _get_venv_executable("python", env_name)
    return str(venv_python) if venv_python.exists() else sys.executable

def _remote_active() -> bool:
    return taskbridge_adapter.get_active_session()[0] is not None


def _remote_path(base_path: str, file_path: str) -> str:
    if not file_path:
        return base_path
    if os.path.isabs(file_path):
        return file_path
    return os.path.join(base_path or "/app", file_path)



def _is_protected_target(file_path: str) -> bool:
    if os.environ.get("PLE_ALLOW_SELF_EDIT") == "1" or os.environ.get("AGI_ALLOW_SELF_EDIT") == "1":
        return False
    p = Path(file_path)
    resolved = p.resolve() if p.is_absolute() else (Path(base_path_str) / p).resolve()
    if resolved.is_relative_to(_HARNESS_DIR):
        rel = resolved.relative_to(_HARNESS_DIR)
        top = rel.parts[0] if rel.parts else ""
        return top not in _ALLOWED_HARNESS_SUBDIRS
    return False


def read_file(base_path: str, file_path: str) -> str:
    """
    Read content from a file with proper error handling.

    Args:
        base_path (str): The base directory where the file is located.
        file_path (str): The path to the file to read, relative to base_path.

    Returns:
        str: JSON string with status, message, file_content, and file_path (or error_message).
    """
    if _remote_active():
        target = _remote_path(base_path, file_path)
        try:
            content = taskbridge_adapter.bridge_read_file(target).decode("utf-8", errors="replace")
            return json.dumps({
                "status": "success",
                "message": f"File read successful: {file_path}",
                "file_content": content,
                "file_path": target,
            })
        except Exception as e:
            return json.dumps({"status": "error", "error_message": str(e)})
    try:
        abs_path = Path(get_absolute_path(base_path, file_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_path.exists():
        error_message = f"File not found: {file_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})
    try:
        with open(abs_path, 'r', encoding='utf-8') as f:
            content = f.read()
        result_dict = {
            "status": "success",
            "message": f"File read successful: {file_path}",
            "file_content": content,
            "file_path": str(abs_path)
        }
        logger.debug(f"Successfully read file: {file_path}")
        return json.dumps(result_dict)
    except PermissionError as e:
        error_message = f"Permission error reading file {file_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except Exception as e:
        error_message = f"Error reading file {file_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to read file: {str(e)}"})

def _atomic_write_text(abs_path:Path, content:str) -> str:
    """write UTF-8 text via same-dir temp file + fsync + os.replace;returns 12-char sha256"""
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    fd, tmp_name = tempfile.mkdtemp(dir=str(abs_path.parent),prefix=f".{abs_path.name}.",suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tf:
            tf.write(data)
            tf.flush()
            try:
                os.fsync(tf.fileno())
            except OSError:
                pass
        os.replace(tmp_name, abs_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return hashlib.sha256(data).hexdigest()[:12]

def _check_duplicate_candidates(base_path: str, file_path: str, abs_path: Path) -> List[str]:
    """Detect existing near duplicate files"""
    if abs_path.exists():
        return []
    root = Path(base_path).resolve()
    name_low = abs_path.name.lower()
    stem_norm = re.sub(
        r"([_-](v\d+|r\d+|copy|final|backup|bak|new|updated|fixed|draft|old|\d+))+$",
        "",
        abs_path.stem.lower(),
    )
    skip = {".git","__pycache__",".venv","venv","node_modules",".agent_state",".pytest_cache"}
    hits: List[str] = []
    if abs_path.parent.is_dir():
        for sibling in abs_path.parent.iterdir():
            if not sibling.isfile() or sibling.suffix.lower() != abs_path.suffix.lower():
                continue
            sib_norm = re.sub(
                r"([_-](v\d+|r\d+|rev\d+|copy|final|backup|new|updated|fixed|draft|old|\d+))+$",
                "",
                sibling.stem.lower(),
            )
            if sibling.name.lower() == name_low or (stem_norm and len(stem_norm) >= 3 and sib_norm == stem_norm):
                try:
                    hits.append(str(sibling.relative_to(root)))
                except ValueError:
                    hits.append(str(sibling))
    if len(hits) < 3 and root.is_dir():
        checked = 0
        for cand in root.rglob(abs_path.name):
            checked += 1
            if checked > 20:
                break
            if any(part in skip for part in cand.parts) or cand == abs_path:
                continue
            if cand.is_file():
                try:
                    rel = str(cand.relative_to(root))
                except ValueError:
                    rel = str(cand)
                if rel not in hits:
                    hits.append(rel)
    return hits[:5]
    

def write_file(base_path: str, file_path: str, content: str) -> str:
    """
    Write content to a file with proper error handling.

    Args:
        base_path (str): The base directory where the file should be written.
        file_path (str): The path to the file to write, relative to base_path.
        content (str): The content to write into the file.

    Returns:
        str: JSON string with status, message, and file_path (or error_message).
    """
    if _is_protected_target(file_path):
        return json.dumps({
            "status": "error",
            "error_message": (
                f"Refusing to overwrite protected harness file '{file_path}'. "
                "Write task deliverables inside the active working directory, custom_tools/, or .agent_state/."
            ),
        })
    if _remote_active():
        target = _remote_path(base_path, file_path)
        try:
            written = taskbridge_adapter.bridge_write_file(target, content)
            return json.dumps({
                "status": "success",
                "message": f"File write successful: {file_path}",
                "file_path": target,
                "bytes_written": written,
            })
        except Exception as e:
            return json.dumps({"status": "error", "error_message": str(e)})
    try:
        abs_path = Path(get_absolute_path(base_path, file_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    dup_hits = _check_duplicate_candidates(base_path,file_path,abs_path)
    try:
        sha12 = _atomic_write_text(abs_path, content)
        result_dict = {
            "status": "success",
            "message": f"File write successful: {file_path}",
            "file_path": str(abs_path),
            "sha256": sha12,
        }
        if dup_hits:
            result_dict["duplicate_warning"] = (
                f"Similar existing file(s) found: {dup_hits}."
                "Prefer patch_file() on the canonical file instead of creating versioned copies."
            )
        logger.debug(f"Successfully wrote to file: {file_path}")
        return json.dumps(result_dict)
    except PermissionError as e:
        error_message = f"Permission error writing file {file_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except OSError as e:
        error_message = f"OS error writing file {file_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Operating system error: {str(e)}"})
    except Exception as e:
        error_message = f"Error writing file {file_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to write file: {str(e)}"})


def _init_repo(repo_path: str) -> str:
    """
    Initialize or open a Git repository at the specified path.

    Returns:
        str: The absolute path of the Git repository on success, "" on failure.
    """
    repo_p = Path(repo_path).resolve()
    try:
        if not (repo_p / '.git').exists():
            git.Repo.init(repo_p)
            logger.info(f"Initialized new Git repository in: {repo_p}")
            return str(repo_p)
        else:
            logger.info(f"Opened existing Git repository in: {repo_p}")
            return str(repo_p)
    except git.exc.InvalidGitRepositoryError:
        git.Repo.init(repo_p)
        logger.warning(f"Invalid Git repository detected, initialized a new one in: {repo_p}")
        return str(repo_p)
    except Exception as e:
        error_message = f"Error initializing/opening Git repository in {repo_p}: {str(e)}"
        logger.error(error_message)
        return ""


def commit_changes(repo_path: str, file_path: str, commit_message: str) -> str:
    """
    Commit changes to a Git repository.

    Accepts either a relative `file_path` (resolved against `repo_path`) or an
    absolute `file_path` inside `repo_path`.
    """
    repo_result_path = _init_repo(repo_path)
    if not repo_result_path:
        error_message = f"Git repository not initialized at: {repo_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})
    try:
        repo_p = Path(repo_result_path).resolve()
        target_p = Path(get_absolute_path(str(repo_p), file_path))
        rel_path = target_p.relative_to(repo_p)

        repo_obj = git.Repo(repo_p)
        repo_obj.index.add([str(rel_path)])

        if repo_obj.is_dirty(index=True, working_tree=False, untracked_files=False):
            commit = repo_obj.index.commit(commit_message)
            result_dict = {
                "status": "success",
                "message": "Committed",
                "commit_id": commit.hexsha[:7]
            }
            logger.debug(f"Committed changes to {rel_path} in {repo_p} with ID: {commit.hexsha}")
            return json.dumps(result_dict)
        else:
            result_dict = {
                "status": "success",
                "message": "No changes to commit",
                "commit_id": ""
            }
            logger.debug(f"No changes to commit in {repo_p}")
            return json.dumps(result_dict)
    except Exception as e:
        error_message = f"Git commit error: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})


def load_config(config_path: str) -> str:
    """
    Load configuration from a specified file.
    """
    result_str = read_file(base_path_str, config_path)
    result_dict = json.loads(result_str)
    if result_dict["status"] == "success":
        logger.debug(f"Successfully loaded config from: {config_path}")
        return result_dict["file_content"]
    else:
        logger.warning(f"Failed to load configuration from: {config_path}. Returning empty string.")
        return ""


def save_config(config_path: str, config_data_json_str: str) -> str:
    """
    Save configuration data to a specified file.
    """
    try:
        result_str = write_file(
            base_path_str,
            config_path,
            config_data_json_str
        )
        result_dict = json.loads(result_str)
        if result_dict["status"] == "success":
            logger.debug(f"Successfully saved config to: {config_path}")
        return json.dumps(result_dict)
    except Exception as e:
        error_message = f"Error saving config to {config_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to save config: {str(e)}"})


def update_config(current_config_json_str: str, config_path: str, key_path: str, new_value_str: str) -> str:
    """
    Update a specific configuration value within a JSON configuration.
    """
    try:
        config_data = json.loads(current_config_json_str)
        keys = key_path.split('.')
        current = config_data
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]

        try:
            new_value_parsed = json.loads(new_value_str)
        except json.JSONDecodeError:
            new_value_parsed = new_value_str

        old_value = current.get(keys[-1])
        current[keys[-1]] = new_value_parsed

        save_result_str = save_config(config_path, json.dumps(config_data))
        save_result_dict = json.loads(save_result_str)

        if save_result_dict["status"] == "success":
            logger.info(f"Configuration updated: {key_path} from '{old_value}' to '{new_value_parsed}' in {config_path}")
            return json.dumps({
                "status": "success",
                "message": f"Configuration updated successfully: {key_path}",
                "old_value": str(old_value),
                "new_value": str(new_value_parsed)
            })
        else:
            return json.dumps(save_result_dict)
    except json.JSONDecodeError as e:
        error_message = f"Error decoding JSON for config data or new_value: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to process config data: {str(e)}"})
    except Exception as e:
        error_message = f"Error updating config {key_path} in {config_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to update config: {str(e)}"})


deployment_history = []

base_path_str = _resolve_initial_base_path()
DEFAULT_WORKSPACE = base_path_str
config_dir_str = str(Path(base_path_str) / "configs")
system_config_path_str = str(Path(config_dir_str) / "system_config.json")
try:
    if not ensure_base_path_exists(base_path_str):
        raise PermissionError(f"Base path not writable: {base_path_str}")
    os.makedirs(config_dir_str, exist_ok=True)
except OSError as exc:
    logger.warning(
        "Config directory not writable at import (%s); using temp fallback: %s",
        config_dir_str,
        exc,
    )
    config_dir_str = str(Path(tempfile.gettempdir()) / "agi_configs")
    os.makedirs(config_dir_str, exist_ok=True)
    system_config_path_str = str(Path(config_dir_str) / "system_config.json")

system_config_json_str = (
    load_config(system_config_path_str)
    if Path(system_config_path_str).exists()
    else ""
)

ensure_base_path_exists(base_path_str)
os.makedirs(config_dir_str, exist_ok=True)

system_config_json_str = load_config(system_config_path_str)
system_config = json.loads(system_config_json_str) if system_config_json_str else {}


def set_base_path(new_base_path: str) -> str:
    """
    Update the active base path at runtime when the project root is not known beforehand.
    Ensures the directory and config directory exist and reloads `system_config`.
    """
    global base_path_str, DEFAULT_WORKSPACE, config_dir_str, system_config_path_str, system_config

    resolved = new_base_path if _remote_active() else str(Path(new_base_path).resolve())
    base_path_str = resolved
    DEFAULT_WORKSPACE = resolved
    config_dir_str = str(Path(base_path_str) / "configs")
    system_config_path_str = str(Path(config_dir_str) / "system_config.json")
    if not _remote_active():
        try:
            ensure_base_path_exists(resolved)
            os.makedirs(config_dir_str, exist_ok=True)
        except OSError as exc:
            logger.warning(
                "Config directory not writable in set_base_path (%s); using temp fallback: %s",
                config_dir_str,
                exc,
            )
            config_dir_str = str(Path(tempfile.gettempdir()) / "agi_configs")
            os.makedirs(config_dir_str, exist_ok=True)
            system_config_path_str = str(Path(config_dir_str) / "system_config.json")
        reloaded = (
            load_config(system_config_path_str)
            if Path(system_config_path_str).exists()
            else ""
        )
        system_config = json.loads(reloaded) if reloaded else {}
    else:
        system_config = {}

    return json.dumps({
        "status": "success",
        "message": f"Base path set to {base_path_str}",
        "base_path": base_path_str
    })




# --- Clean LLM-Facing Workspace Wrappers (base_path bound to DEFAULT_WORKSPACE) ---


def read_workspace_file(
    file_path: Annotated[
        str,
        Field(
            min_length=1,
            description=(
                "Path to the file to read, relative to the workspace root "
                "(e.g. 'agent.py' or 'custom_tools/cad_tool.py')."
            ),
        ),
    ],
) -> str:
    """Read a file inside the default workspace without requiring `base_path`."""
    return read_file(DEFAULT_WORKSPACE, file_path)


def write_workspace_file(
    file_path: Annotated[
        str,
        Field(
            min_length=1,
            description=(
                "Path to the file to write, relative to the workspace root "
                "(e.g. 'custom_tools/cad_tool.py')."
            ),
        ),
    ],
    content: Annotated[
        str,
        Field(description="Full text content to write into the file."),
    ],
) -> str:
    """Write content to a file inside the default workspace without requiring `base_path`."""
    return write_file(DEFAULT_WORKSPACE, file_path, content)


def read_workspace_file_slice(
    file_path: Annotated[
        str,
        Field(
            min_length=1,
            description="Path to the file to read, relative to the workspace root.",
        ),
    ],
    start_line: Annotated[int, Field(ge=1, description="1-based starting line number.")] = 1,
    num_lines: Annotated[int, Field(ge=1, le=200, description="Number of lines to read (1-200).")] = 120,
) -> str:
    """Read a line-numbered slice of a file inside the default workspace."""
    return read_file_slice(DEFAULT_WORKSPACE, file_path, start_line=start_line, num_lines=num_lines)


def grep_workspace_file(
    file_path: Annotated[
        str,
        Field(
            min_length=1,
            description="Path to the file to search, relative to the workspace root.",
        ),
    ],
    query: Annotated[str, Field(min_length=1, description="Case-insensitive search query.")],
    context_lines: Annotated[int, Field(ge=0, le=20, description="Surrounding context lines (0-20).")] = 2,
    max_matches: Annotated[int, Field(ge=1, le=100, description="Maximum matches to return (1-100).")] = 40,
) -> str:
    """Search a single file inside the default workspace for `query`."""
    return grep_file(
        DEFAULT_WORKSPACE,
        file_path,
        query,
        context_lines=context_lines,
        max_matches=max_matches,
    )

# --- Existing Tool Implementations (with docstrings) ---

def read_file_slice(
    base_path: str, file_path: str, start_line: int = 1, num_lines: int = 120
) -> str:
    """
    Read a line-numbered slice of a file (capped at 200 lines per call) to keep
    agent context small and fast.
    """
    try:
        abs_path = Path(get_absolute_path(base_path, file_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_path.exists():
        error_message = f"File not found: {file_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    try:
        start = max(1, int(start_line))
        count = max(1, min(int(num_lines), 200))
        with open(abs_path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.read().splitlines()

        total_lines = len(lines)
        end = min(total_lines, start - 1 + count)
        if total_lines == 0:
            numbered = ""
            start, end = 0, 0
        elif start > total_lines:
            numbered = ""
            end = total_lines
        else:
            numbered = "\n".join(
                f"{idx}: {lines[idx - 1]}" for idx in range(start, end + 1)
            )

        return json.dumps({
            "status": "success",
            "message": f"Read {file_path} L{start}-{end} of {total_lines}",
            "file_path": str(abs_path),
            "start_line": start,
            "end_line": end,
            "total_lines": total_lines,
            "has_more": end < total_lines,
            "file_content": numbered,
        })
    except PermissionError as e:
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except Exception as e:
        return json.dumps({"status": "error", "error_message": f"Failed to read file: {str(e)}"})


def grep_file(
    base_path: str,
    file_path: str,
    query: str,
    context_lines: int = 2,
    max_matches: int = 40,
) -> str:
    """
    Search a single file for `query` (case-insensitive) and return matching line
    numbers with surrounding context lines.
    """
    try:
        abs_path = Path(get_absolute_path(base_path, file_path))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_path.is_file():
        return json.dumps({"status": "error", "error_message": f"File not found: {file_path}"})
    if not query.strip():
        return json.dumps({"status": "error", "error_message": "Query cannot be empty."})

    try:
        lines = abs_path.read_text(encoding='utf-8', errors='replace').splitlines()
        needle = query.lower()
        ctx = max(0, min(int(context_lines), 10))
        cap = max(1, min(int(max_matches), 100))

        hit_indices = [i for i, line in enumerate(lines) if needle in line.lower()]
        if not hit_indices:
            return json.dumps({
                "status": "success",
                "file_path": str(abs_path),
                "total_lines": len(lines),
                "match_count": 0,
                "matches": "No matches found.",
            })

        shown_ranges = []
        for idx in hit_indices[:cap]:
            lo = max(0, idx - ctx)
            hi = min(len(lines) - 1, idx + ctx)
            if shown_ranges and lo <= shown_ranges[-1][1] + 1:
                shown_ranges[-1] = (shown_ranges[-1][0], max(shown_ranges[-1][1], hi))
            else:
                shown_ranges.append((lo, hi))

        blocks = []
        for lo, hi in shown_ranges:
            block = [f"{i + 1}: {lines[i]}" for i in range(lo, hi + 1)]
            blocks.append("\n".join(block))

        return json.dumps({
            "status": "success",
            "file_path": str(abs_path),
            "total_lines": len(lines),
            "match_count": len(hit_indices),
            "matches": "\n---\n".join(blocks),
        })
    except Exception as e:
        return json.dumps({"status": "error", "error_message": f"Failed to search file: {str(e)}"})


def read_system_file(file_path: str, start_line: int = 1, num_lines: int = 120) -> str:
    """
    Read a line-numbered slice of a system-managed file (default: lines 1-120).
    """
    return read_file_slice(base_path_str, file_path, start_line=start_line, num_lines=num_lines)


def grep_system_file(
    file_path: str, query: str, context_lines: int = 2, max_matches: int = 40
) -> str:
    """
    Search a system-managed file for `query` and return matching line numbers + context.
    """
    return grep_file(
        base_path_str,
        file_path,
        query,
        context_lines=context_lines,
        max_matches=max_matches,
    )


def patch_system_file(file_path: str, old_text: str, new_text: str) -> str:
    """
    Apply a surgical search-and-replace patch to a file without committing.
    Use `commit_system_files` afterwards when ready to commit.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_path.is_file():
        return json.dumps({"status": "error", "error_message": f"File not found: {file_path}"})
    if not old_text:
        return json.dumps({"status": "error", "error_message": "old_text cannot be empty."})

    content = abs_path.read_text(encoding='utf-8')
    occurrences = content.count(old_text)
    if occurrences == 0:
        return json.dumps({
            "status": "error",
            "error_message": "old_text not found in file. Re-read the target lines first.",
        })
    if occurrences > 1:
        return json.dumps({
            "status": "error",
            "error_message": f"old_text matched {occurrences} times; include more surrounding lines to make it unique.",
        })

    updated = content.replace(old_text, new_text, 1)
    return modify_system_file(file_path, updated)


def modify_system_file(file_path: str, new_content: str) -> str:
    """
    Modify a system-managed file directly without running Git.
    Use `commit_system_files` afterwards when ready to commit.
    """
    write_result_str = write_file(base_path_str, file_path, new_content)
    write_result_dict = json.loads(write_result_str)
    if write_result_dict["status"] != "success":
        return json.dumps(write_result_dict)

    return json.dumps({
        "status": "success",
        "file_path": file_path,
    })


def commit_system_files(file_paths: List[str], commit_message: str) -> str:
    """
    Stage one or more edited files and commit them directly to Git with minimal output.
    """
    if not commit_message.strip():
        return json.dumps({"status": "error", "error_message": "commit_message cannot be empty."})

    paths = [file_paths] if isinstance(file_paths, str) else list(file_paths)
    if not paths:
        return json.dumps({"status": "error", "error_message": "file_paths cannot be empty."})

    repo_result_path = _init_repo(base_path_str)
    if not repo_result_path:
        return json.dumps({"status": "error", "error_message": f"Git repo not initialized at: {base_path_str}"})

    try:
        repo_p = Path(repo_result_path).resolve()
        rel_paths = [
            str(Path(get_absolute_path(str(repo_p), p)).relative_to(repo_p))
            for p in paths
        ]
        repo_obj = git.Repo(repo_p)
        repo_obj.index.add(rel_paths)

        if repo_obj.is_dirty(index=True, working_tree=False, untracked_files=False):
            commit = repo_obj.index.commit(commit_message)
            return json.dumps({
                "status": "success",
                "commit_id": commit.hexsha[:7],
                "files": rel_paths,
            })
        return json.dumps({
            "status": "success",
            "message": "No changes to commit",
            "commit_id": "",
        })
    except Exception as e:
        return json.dumps({"status": "error", "error_message": f"Git commit error: {str(e)}"})


def apply_configuration_update(config_key: str, new_value: str) -> str:
    """
    Apply a configuration update to the system's primary configuration file.
    """
    global system_config

    result_str = update_config(
        json.dumps(system_config),
        system_config_path_str,
        config_key,
        new_value
    )
    result_dict = json.loads(result_str)

    if result_dict["status"] == "success":
        reloaded_config_str = load_config(system_config_path_str)
        system_config = json.loads(reloaded_config_str) if reloaded_config_str else {}
    return json.dumps(result_dict)


def debug_check(agent_name: str, debug_query: str) -> str:
    """
    Perform a debug check on a specified agent.
    """
    logger.info(f"Running debug check for agent '{agent_name}' with query: '{debug_query}'")
    agent_config = system_config.get("agents", {}).get(agent_name, {})
    debug_output = f"Debug results for {agent_name}:\n"
    debug_output += f"Agent Status: {agent_config.get('status', 'unknown')}\n"
    debug_output += f"Last Active: {agent_config.get('last_active', 'unknown')}\n"
    debug_output += f"Query: {debug_query}\n"
    return json.dumps({
        "status": "success",
        "message": f"Debug check completed for {agent_name}",
        "debug_output": debug_output,
        "agent_name": agent_name
    })


# --- Directory, File, and Shell Functions ---
def read_workspace_file(
    file_path: Annotated[
        str,
        Field(min_length=1, description="Relative path inside the workspace (e.g. 'notes.md' or 'src/main.py')."),
    ],
) -> str:
    """Read a file inside the active workspace (`DEFAULT_WORKSPACE`)."""
    return read_file(DEFAULT_WORKSPACE, file_path)


def write_workspace_file(
    file_path: Annotated[
        str,
        Field(min_length=1, description="Relative path inside the workspace to write (e.g. 'custom_tools/my_tool.py')."),
    ],
    content: Annotated[
        str,
        Field(description="Full UTF-8 text content to write to the file."),
    ],
) -> str:
    """Create or overwrite a file inside the active workspace (`DEFAULT_WORKSPACE`)."""
    return write_file(DEFAULT_WORKSPACE, file_path, content)


def read_workspace_file_slice(
    file_path: Annotated[
        str,
        Field(min_length=1, description="Relative path inside the workspace."),
    ],
    start_line: Annotated[int, Field(ge=1, description="1-indexed start line.")] = 1,
    num_lines: Annotated[int, Field(ge=1, le=500, description="Number of lines to read.")] = 120,
) -> str:
    """Read a bounded slice of lines from a file inside the active workspace (`DEFAULT_WORKSPACE`)."""
    return read_file_slice(DEFAULT_WORKSPACE, file_path, start_line=start_line, num_lines=num_lines)


def grep_workspace_file(
    file_path: Annotated[
        str,
        Field(min_length=1, description="Relative path inside the workspace."),
    ],
    query: Annotated[
        str,
        Field(min_length=1, description="Substring or regex pattern to search for."),
    ],
    context_lines: Annotated[int, Field(ge=0, le=20)] = 2,
    max_matches: Annotated[int, Field(ge=1, le=200)] = 40,
) -> str:
    """Search for matching lines inside a workspace file (`DEFAULT_WORKSPACE`)."""
    return grep_file(DEFAULT_WORKSPACE, file_path, query, context_lines=context_lines, max_matches=max_matches)

def list_directory_contents(dir_path: str = "", include_hidden: bool = False, recursive: bool = False) -> str:
    """
    List the contents of a directory within the base project directory.
    """
    if _remote_active():
        target = _remote_path(base_path_str, dir_path or ".")
        q_target = shlex.quote(target)
        if recursive:
            cmd = f"find {q_target} -maxdepth 4 | head -n 500"
        else:
            flag = "-la" if include_hidden else "-1"
            cmd = f"ls {flag} {q_target}"
        try:
            res = taskbridge_adapter.bridge_exec(cmd, timeout_sec=60)
            lines = [ln for ln in (res.get("output") or "").splitlines() if ln.strip()]
            return json.dumps({
                "status": "success" if res.get("exit_code") == 0 else "error",
                "message": f"Directory contents listed: {dir_path or '.'}",
                "truncated": len(lines) >= 500,
                "contents": lines,
            })
        except Exception as e:
            return json.dumps({"status": "error", "error_message": str(e)})
    try:
        abs_dir_path = Path(get_absolute_path(base_path_str, dir_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_dir_path.is_dir():
        error_message = f"Directory not found or is not a directory: {dir_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    try:
        contents = []
        truncated = False
        if recursive:
            for root, dirs, files in os.walk(abs_dir_path):
                dirs[:] = [
                    d for d in dirs
                    if d not in _SKIP_DIRS and (include_hidden or not d.startswith('.'))
                ]
                relative_root = Path(root).relative_to(abs_dir_path)
                for d in dirs:
                    contents.append(str(relative_root / d) + os.sep)
                for f in files:
                    if not include_hidden and f.startswith('.'):
                        continue
                    contents.append(str(relative_root / f))
                    if len(contents) >= 500:
                        truncated = True
                        break
                if truncated:
                    break
        else:
            for entry in os.listdir(abs_dir_path):
                if not include_hidden and entry.startswith('.'):
                    continue
                full_path = abs_dir_path / entry
                if full_path.is_dir():
                    contents.append(entry + os.sep)
                else:
                    contents.append(entry)

        result_dict = {
            "status": "success",
            "message": f"Directory contents listed: {dir_path or '.'}",
            "truncated": truncated,
            "contents": sorted(contents)
        }
        logger.debug(f"Successfully listed directory: {dir_path}")
        return json.dumps(result_dict)
    except PermissionError as e:
        error_message = f"Permission error listing directory {dir_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except Exception as e:
        error_message = f"Error listing directory {dir_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to list directory: {str(e)}"})


def create_directory(dir_path: str) -> str:
    """
    Create a new directory within the base project path.
    """
    try:
        abs_dir_path = Path(get_absolute_path(base_path_str, dir_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    try:
        os.makedirs(abs_dir_path, exist_ok=True)
        result_dict = {
            "status": "success",
            "message": f"Directory created: {dir_path}",
            "path": str(abs_dir_path)
        }
        logger.info(f"Directory created: {dir_path}")
        return json.dumps(result_dict)
    except PermissionError as e:
        error_message = f"Permission error creating directory {dir_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except OSError as e:
        error_message = f"OS error creating directory {dir_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Operating system error: {str(e)}"})
    except Exception as e:
        error_message = f"Error creating directory {dir_path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to create directory: {str(e)}"})


def delete_path(path: str, is_dir: bool = False) -> str:
    """
    Delete a file or directory within the base project path.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if abs_path == Path(base_path_str).resolve():
        return json.dumps({"status": "error", "error_message": "Refusing to delete base path root."})

    if not abs_path.exists():
        error_message = f"Path not found: {path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    try:
        if abs_path.is_file() and not is_dir:
            os.remove(abs_path)
            message = f"File deleted: {path}"
            logger.info(message)
            return json.dumps({"status": "success", "message": message, "path": str(abs_path)})
        elif abs_path.is_dir() and is_dir:
            shutil.rmtree(abs_path)
            message = f"Directory and its contents deleted: {path}"
            logger.info(message)
            return json.dumps({"status": "success", "message": message, "path": str(abs_path)})
        elif abs_path.is_dir() and not is_dir:
            error_message = f"Path {path} is a directory. Set is_dir=True to delete a directory (recursively)."
            logger.error(error_message)
            return json.dumps({"status": "error", "error_message": error_message})
        else:
            error_message = f"Mismatch: Path {path} is a file but is_dir was True, or unknown path type."
            logger.error(error_message)
            return json.dumps({"status": "error", "error_message": error_message})
    except PermissionError as e:
        error_message = f"Permission error deleting {path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Permission denied: {str(e)}"})
    except OSError as e:
        error_message = f"OS error deleting {path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Operating system error: {str(e)}"})
    except Exception as e:
        error_message = f"Error deleting {path}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": f"Failed to delete path: {str(e)}"})


def _resolve_shell(interpreter: str = "auto") -> dict:
    """Resolve a portable shell/script interpreter without hard-coding OS assumptions."""
    req = (interpreter or "auto").strip().lower()
    is_win = os.name == "nt"

    def _info(name: str, path: str) -> dict:
        lower = name.lower()
        if "pwsh" in lower or "powershell" in lower:
            kind = "powershell"
        elif lower in ("cmd", "cmd.exe"):
            kind = "cmd"
        elif lower in ("python", "python3"):
            kind = "python"
        else:
            kind = "posix"
        return {"name": name, "path": path, "kind": kind}

    if req in ("python", "python3"):
        return _info("python", sys.executable)

    if req != "auto":
        found = shutil.which(req)
        if found:
            return _info(req, found)
        if req == "sh" and not is_win and Path("/bin/sh").exists():
            return _info("sh", "/bin/sh")
        raise RuntimeError(f"Requested shell interpreter '{interpreter}' was not found on PATH.")

    if is_win:
        for cand in ("pwsh", "powershell", "cmd.exe", "cmd"):
            found = shutil.which(cand)
            if found:
                return _info(cand, found)
        return _info("cmd.exe", os.environ.get("COMSPEC", "cmd.exe"))

    for cand in ("bash", "zsh", "sh"):
        found = shutil.which(cand)
        if found:
            return _info(cand, found)
    if Path("/bin/sh").exists():
        return _info("sh", "/bin/sh")
    raise RuntimeError("No supported POSIX shell (bash, zsh, sh) found on this system.")


def _build_command_argv(command: str, shell_info: dict) -> list[str]:
    kind = shell_info["kind"]
    path = shell_info["path"]
    if kind == "powershell":
        return [path, "-NoProfile", "-NonInteractive", "-Command", command]
    if kind == "cmd":
        return [path, "/d", "/s", "/c", command]
    if kind == "python":
        return [path, "-c", command]
    return [path, "-c", command]


def _build_shell_env(extra_env: dict | None = None) -> dict:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PIP_NO_INPUT", "1")
    env.setdefault("GIT_PAGER", "cat")
    env.setdefault("PAGER", "cat")
    env.setdefault("CI", "1")
    env.setdefault("TERM", "dumb")
    env.setdefault("NO_COLOR", "1")
    if os.name == "posix" and sys.platform.startswith("linux"):
        env.setdefault("DEBIAN_FRONTEND", "noninteractive")
    if extra_env and isinstance(extra_env, dict):
        for k, v in extra_env.items():
            if v is None:
                env.pop(str(k), None)
            else:
                env[str(k)] = str(v)
    return env


def _shell_state_snapshot(abs_cwd: Path, shell_info: dict, env: dict) -> dict:
    return {
        "cwd": str(abs_cwd),
        "os": sys.platform,
        "shell": shell_info["path"],
        "shell_kind": shell_info["kind"],
        "virtual_env": env.get("VIRTUAL_ENV") or env.get("CONDA_PREFIX") or "",
        "python": sys.executable,
    }


def _jobs_dir() -> Path:
    d = Path(base_path_str) / ".agent_state" / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _job_meta_path(job_id: str) -> Path:
    return _jobs_dir() / f"{job_id}.json"


def _save_job_meta(meta: dict) -> None:
    try:
        _job_meta_path(meta["job_id"]).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception:
        pass


def _load_job_meta(job_id: str) -> dict | None:
    p = _job_meta_path(job_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "posix":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        return False


def _read_log_stream(path: Path, offset: int = 0, tail_chars: int = 4000, incremental: bool = False) -> dict:
    """O(1) bounded log reader supporting tail mode and incremental byte-offset polling."""
    if not path.is_file():
        return {"text": "", "size_bytes": 0, "new_offset": offset, "truncated": False, "mtime": 0.0}
    try:
        st = path.stat()
        size = st.st_size
        mtime = st.st_mtime
        max_bytes = max(tail_chars * 4, 16384)
        if incremental:
            start = max(0, min(offset, size))
            with open(path, "rb") as fh:
                fh.seek(start)
                data = fh.read(max_bytes)
                new_offset = start + len(data)
                truncated = new_offset < size
        else:
            start = max(0, size - max_bytes)
            with open(path, "rb") as fh:
                fh.seek(start)
                data = fh.read()
                new_offset = size
                truncated = start > 0
        text = data.decode("utf-8", errors="replace")
        if not incremental and len(text) > tail_chars:
            text = text[-tail_chars:]
            truncated = True
        return {
            "text": text,
            "size_bytes": size,
            "new_offset": new_offset,
            "truncated": truncated,
            "mtime": mtime,
        }
    except Exception as e:
        return {"text": f"[log read error: {e}]", "size_bytes": 0, "new_offset": offset, "truncated": False, "mtime": 0.0}


def _terminate_process_tree(proc: subprocess.Popen | None, pid: int | None = None) -> bool:
    """Terminate a process and all its child processes cross-platform."""
    import signal

    target_pid = pid if pid is not None else (proc.pid if proc is not None else 0)
    if not target_pid:
        return False

    if os.name == "posix":
        try:
            os.killpg(target_pid, signal.SIGTERM)
        except Exception:
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if proc is not None:
            try:
                proc.wait(timeout=5)
                return True
            except subprocess.TimeoutExpired:
                pass
        else:
            time.sleep(0.5)
        try:
            os.killpg(target_pid, signal.SIGKILL)
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
        return True

    # Windows
    try:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(target_pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return True
    except Exception:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        return False


def _popen_kwargs(abs_cwd: Path, env: dict, stdout_fh, stderr_fh) -> dict:
    kw: dict = {
        "cwd": abs_cwd,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": stdout_fh,
        "stderr": stderr_fh,
        "text": True,
    }
    if os.name == "posix":
        kw["start_new_session"] = True
    elif os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    return kw


import threading as _threading

_JOB_ALERTS: list[dict] = []
_JOB_ALERT_LOCK = _threading.Lock()
_JOB_ALERT_CALLBACKS: list = []
_WATCHER_STARTED = False
_WATCHER_LOCK = _threading.Lock()
_DEFAULT_STALL_AFTER_S = float(os.environ.get("AGI_JOB_STALL_AFTER_S", "300"))
_DEFAULT_WATCH_INTERVAL_S = float(os.environ.get("AGI_JOB_WATCH_INTERVAL", "2.0"))


def register_job_alert_callback(callback) -> None:
    """Register a callable(alert_dict) invoked whenever a background job emits an alert."""
    with _JOB_ALERT_LOCK:
        if callback not in _JOB_ALERT_CALLBACKS:
            _JOB_ALERT_CALLBACKS.append(callback)


def _emit_job_alert(alert: dict) -> None:
    with _JOB_ALERT_LOCK:
        _JOB_ALERTS.append(alert)
        callbacks = list(_JOB_ALERT_CALLBACKS)
    for cb in callbacks:
        try:
            cb(alert)
        except Exception:
            pass


def _sample_process_activity(pid: int) -> dict:
    """Sample combined CPU time, disk I/O bytes, and state across a PID and its children."""
    info = {
        "has_psutil": False,
        "cpu_time_s": None,
        "io_bytes": None,
        "states": [],
    }
    if pid <= 0:
        return info
    try:
        import psutil
        root = psutil.Process(pid)
        procs = [root]
        try:
            procs.extend(root.children(recursive=True))
        except Exception:
            pass
        cpu_total = 0.0
        io_total = 0
        has_io = False
        states = []
        for p in procs:
            try:
                ct = p.cpu_times()
                cpu_total += float(ct.user) + float(ct.system)
                states.append(str(p.status()))
            except Exception:
                continue
            try:
                io = p.io_counters()
                io_total += int(io.read_bytes) + int(io.write_bytes)
                has_io = True
            except Exception:
                pass
        info["has_psutil"] = True
        info["cpu_time_s"] = cpu_total
        info["io_bytes"] = io_total if has_io else None
        info["states"] = states
    except Exception:
        pass
    return info


def _job_watcher_loop() -> None:
    """Daemon thread monitoring active background jobs for completion, failure, or stalls."""
    while True:
        time.sleep(max(0.25, _DEFAULT_WATCH_INTERVAL_S))
        now = time.time()
        with _JOB_ALERT_LOCK:
            job_ids = list(_BG_JOBS.keys())
        for job_id in job_ids:
            job = _BG_JOBS.get(job_id)
            if not job or job.get("_alerted_done"):
                continue
            if job.get("status") == "stopped":
                job["_alerted_done"] = True
                continue

            proc = job.get("proc")
            pid = int(job.get("pid") or 0)
            stdout_path = Path(job.get("stdout_log_path", ""))
            stderr_path = Path(job.get("stderr_log_path", ""))

            rc = proc.poll() if proc is not None else None
            alive = (rc is None) if proc is not None else _is_pid_alive(pid)

            so = _read_log_stream(stdout_path, tail_chars=1500, incremental=False)
            se = _read_log_stream(stderr_path, tail_chars=1500, incremental=False)
            cur_size = so["size_bytes"] + se["size_bytes"]
            last_size = int(job.get("_last_output_bytes", -1))
            if cur_size != last_size:
                job["_last_output_bytes"] = cur_size
                job["_last_progress_at"] = now

            if not alive:
                job["_alerted_done"] = True
                for fh_key in ("stdout_fh", "stderr_fh"):
                    fh = job.get(fh_key)
                    if fh and not fh.closed:
                        try:
                            fh.flush()
                            fh.close()
                        except Exception:
                            pass
                if job.get("script_path"):
                    Path(job["script_path"]).unlink(missing_ok=True)
                    job["script_path"] = ""
                ev_type = "completed" if rc == 0 else ("failed" if rc is not None else "finished")
                job["status"] = "success" if rc == 0 else ("error" if rc is not None else "finished")
                job["return_code"] = rc
                _save_job_meta({k: v for k, v in job.items() if k not in ("proc", "stdout_fh", "stderr_fh") and not k.startswith("_")})
                _emit_job_alert({
                    "type": ev_type,
                    "job_id": job_id,
                    "pid": pid,
                    "return_code": rc,
                    "elapsed_s": round(now - float(job.get("started_at", now)), 1),
                    "command": job.get("command", ""),
                    "stdout_tail": so["text"],
                    "stderr_tail": se["text"],
                    "stdout_log_path": str(stdout_path),
                    "stderr_log_path": str(stderr_path),
                    "timestamp": now,
                })
                continue

            # Multi-signal stall detection (alert only; never auto-kill)
            stall_after_s = float(job.get("stall_after_s", _DEFAULT_STALL_AFTER_S))
            if stall_after_s <= 0:
                continue

            act = _sample_process_activity(pid)
            last_cpu = job.get("_last_cpu_time_s")
            last_io = job.get("_last_io_bytes")
            cpu_delta = None
            io_delta = None
            progressed = False

            if act["has_psutil"]:
                if last_cpu is None or (act["cpu_time_s"] - last_cpu) >= 0.05:
                    progressed = True
                if last_cpu is not None:
                    cpu_delta = round(max(0.0, act["cpu_time_s"] - last_cpu), 3)
                job["_last_cpu_time_s"] = act["cpu_time_s"]

                if act["io_bytes"] is not None:
                    if last_io is None or act["io_bytes"] > last_io:
                        progressed = True
                    if last_io is not None:
                        io_delta = max(0, act["io_bytes"] - last_io)
                    job["_last_io_bytes"] = act["io_bytes"]

            if progressed:
                job["_last_progress_at"] = now

            last_progress_at = float(job.get("_last_progress_at", job.get("started_at", now)))
            last_alert_at = float(job.get("_last_stall_alert_at", 0.0))
            stalled_states = [s for s in act["states"] if s in ("zombie", "stopped")]
            bad_state_trigger = bool(stalled_states) and (now - last_progress_at) >= min(10.0, stall_after_s)
            flat_trigger = (now - last_progress_at) >= stall_after_s

            if (flat_trigger or bad_state_trigger) and (now - last_alert_at) >= stall_after_s:
                job["_last_stall_alert_at"] = now
                reason = f"process state={','.join(stalled_states)}" if bad_state_trigger else (
                    f"no new output, CPU, or I/O progress for {round(now - last_progress_at, 1)}s"
                    if act["has_psutil"]
                    else f"no new output for {round(now - last_progress_at, 1)}s (psutil unavailable)"
                )
                _emit_job_alert({
                    "type": "possible_stall",
                    "job_id": job_id,
                    "pid": pid,
                    "elapsed_s": round(now - float(job.get("started_at", now)), 1),
                    "seconds_since_progress": round(now - last_progress_at, 1),
                    "cpu_delta_s": cpu_delta,
                    "io_delta_bytes": io_delta,
                    "states": act["states"],
                    "reason": reason,
                    "command": job.get("command", ""),
                    "stdout_tail": so["text"],
                    "stderr_tail": se["text"],
                    "stdout_log_path": str(stdout_path),
                    "stderr_log_path": str(stderr_path),
                    "timestamp": now,
                })


def _start_job_watcher() -> None:
    global _WATCHER_STARTED
    with _WATCHER_LOCK:
        if _WATCHER_STARTED:
            return
        t = _threading.Thread(target=_job_watcher_loop, name="agi-job-watcher", daemon=True)
        t.start()
        _WATCHER_STARTED = True


def consume_job_alerts(max_items: int = 20) -> str:
    """Pop and return pending background job alerts (`completed`, `failed`, `possible_stall`)."""
    with _JOB_ALERT_LOCK:
        count = max(1, int(max_items))
        items = _JOB_ALERTS[:count]
        del _JOB_ALERTS[:count]
    return json.dumps({
        "status": "success",
        "count": len(items),
        "alerts": items,
    })


def list_background_commands() -> str:
    """List tracked background jobs (in-memory and persisted on disk) with current status."""
    seen: dict[str, dict] = {}
    jdir = _jobs_dir()
    for mf in sorted(jdir.glob("*.json")):
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            jid = meta.get("job_id")
            if jid:
                seen[jid] = meta
        except Exception:
            continue
    for jid, job in _BG_JOBS.items():
        seen[jid] = {k: v for k, v in job.items() if k not in ("proc", "stdout_fh", "stderr_fh") and not k.startswith("_")}

    rows = []
    now = time.time()
    for jid, meta in seen.items():
        pid = int(meta.get("pid") or 0)
        alive = _BG_JOBS[jid]["proc"].poll() is None if jid in _BG_JOBS else _is_pid_alive(pid)
        rows.append({
            "job_id": jid,
            "pid": pid,
            "status": "running" if alive else meta.get("status", "finished"),
            "return_code": meta.get("return_code"),
            "elapsed_s": round(now - float(meta.get("started_at", now)), 1),
            "command": meta.get("command", ""),
            "cwd": meta.get("cwd", ""),
            "stdout_log_path": meta.get("stdout_log_path", ""),
            "stderr_log_path": meta.get("stderr_log_path", ""),
        })
    return json.dumps({"status": "success", "count": len(rows), "jobs": rows})


def _register_bg_job(
    job_id: str,
    proc: subprocess.Popen,
    stdout_fh,
    stderr_fh,
    stdout_path: Path,
    stderr_path: Path,
    command: str,
    abs_cwd: Path,
    shell_info: dict,
    started_at: float,
    script_path: str = "",
    stall_after_s: float | None = None,
) -> dict:
    meta = {
        "job_id": job_id,
        "pid": proc.pid,
        "command": command,
        "cwd": str(abs_cwd),
        "os": sys.platform,
        "shell": shell_info["path"],
        "shell_kind": shell_info["kind"],
        "started_at": started_at,
        "stdout_log_path": str(stdout_path),
        "stderr_log_path": str(stderr_path),
        "stdout_offset": 0,
        "stderr_offset": 0,
        "status": "running",
        "return_code": None,
        "script_path": script_path,
        "stall_after_s": _DEFAULT_STALL_AFTER_S if stall_after_s is None else float(stall_after_s),
    }
    _BG_JOBS[job_id] = {
        **meta,
        "proc": proc,
        "stdout_fh": stdout_fh,
        "stderr_fh": stderr_fh,
    }
    _save_job_meta(meta)
    _start_job_watcher()
    return meta


def start_background_command(
    command: str,
    cwd: str = "",
    interpreter: str = "auto",
    env: dict | None = None,
) -> str:
    """
    Launch a long-running command (e.g. training, server, large build) detached in the
    background with separate persistent stdout/stderr logs and on-disk job metadata.
    """
    try:
        abs_cwd = Path(get_absolute_path(base_path_str, cwd)) if cwd else Path(base_path_str)
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_cwd.is_dir():
        return json.dumps({"status": "error", "error_message": f"Working directory not found: {cwd}"})

    try:
        shell_info = _resolve_shell(interpreter)
    except RuntimeError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    run_env = _build_shell_env(env)
    argv = _build_command_argv(command, shell_info)
    job_id = uuid.uuid4().hex[:8]
    jdir = _jobs_dir()
    stdout_path = jdir / f"{job_id}.stdout.log"
    stderr_path = jdir / f"{job_id}.stderr.log"

    try:
        stdout_fh = open(stdout_path, "w", encoding="utf-8")
        stderr_fh = open(stderr_path, "w", encoding="utf-8")
        started_at = time.time()
        proc = subprocess.Popen(argv, **_popen_kwargs(abs_cwd, run_env, stdout_fh, stderr_fh))
        _register_bg_job(job_id, proc, stdout_fh, stderr_fh, stdout_path, stderr_path, command, abs_cwd, shell_info, started_at)
        return json.dumps({
            "status": "running",
            "job_id": job_id,
            "pid": proc.pid,
            "stdout_log_path": str(stdout_path),
            "stderr_log_path": str(stderr_path),
            **_shell_state_snapshot(abs_cwd, shell_info, run_env),
            "message": f"Started background job '{job_id}'. Poll with check_background_command('{job_id}').",
        })
    except Exception as e:
        return json.dumps({"status": "error", "error_message": str(e)})


def check_background_command(
    job_id: str,
    tail_chars: int = 4000,
    incremental: bool = False,
    wait_s: float = 0.0,
) -> str:
    """
    Check status, progress timestamps, and separate stdout/stderr output of a background job.
    Supports `incremental=True` (only new bytes since last poll) and `wait_s` (up to 60s).
    Works even after harness restart using persisted `.agent_state/jobs/<job_id>.json`.
    """
    job = _BG_JOBS.get(job_id)
    meta = _load_job_meta(job_id) if job is None else job
    if not meta:
        return json.dumps({"status": "error", "error_message": f"Unknown background job_id '{job_id}'."})

    proc = job.get("proc") if job else None
    pid = int(meta.get("pid") or 0)
    deadline = time.time() + max(0.0, min(float(wait_s or 0.0), 60.0))

    rc = None
    while True:
        if proc is not None:
            rc = proc.poll()
            alive = rc is None
        else:
            alive = _is_pid_alive(pid)
            rc = meta.get("return_code") if not alive else None
        if not alive or time.time() >= deadline:
            break
        time.sleep(0.25)

    if job and rc is not None:
        for fh_key in ("stdout_fh", "stderr_fh"):
            fh = job.get(fh_key)
            if fh and not fh.closed:
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass
        if job.get("script_path"):
            Path(job["script_path"]).unlink(missing_ok=True)
            job["script_path"] = ""

    stdout_path = Path(meta.get("stdout_log_path", ""))
    stderr_path = Path(meta.get("stderr_log_path", ""))
    so = _read_log_stream(stdout_path, int(meta.get("stdout_offset", 0)), int(tail_chars), incremental)
    se = _read_log_stream(stderr_path, int(meta.get("stderr_offset", 0)), int(tail_chars), incremental)

    meta["stdout_offset"] = so["new_offset"]
    meta["stderr_offset"] = se["new_offset"]
    status = "running" if alive else (
        meta.get("status") if meta.get("status") == "stopped" else ("success" if rc == 0 else ("finished" if rc is None else "error"))
    )
    meta["status"] = status
    meta["return_code"] = rc
    _save_job_meta({k: v for k, v in meta.items() if k not in ("proc", "stdout_fh", "stderr_fh")})

    last_mtime = max(so["mtime"], se["mtime"])
    secs_since_output = round(max(0.0, time.time() - last_mtime), 1) if last_mtime > 0 else None

    return json.dumps({
        "status": status,
        "job_id": job_id,
        "pid": pid,
        "return_code": rc,
        "elapsed_s": round(time.time() - float(meta.get("started_at", time.time())), 1),
        "seconds_since_last_output": secs_since_output,
        "stdout": so["text"],
        "stderr": se["text"],
        "stdout_size_bytes": so["size_bytes"],
        "stderr_size_bytes": se["size_bytes"],
        "stdout_truncated": so["truncated"],
        "stderr_truncated": se["truncated"],
        "stdout_log_path": str(stdout_path),
        "stderr_log_path": str(stderr_path),
        "cwd": meta.get("cwd", ""),
        "shell": meta.get("shell", ""),
        "os": meta.get("os", sys.platform),
    })


def stop_background_command(job_id: str) -> str:
    """Terminate a running background job and its entire child process tree by `job_id`."""
    job = _BG_JOBS.get(job_id)
    meta = _load_job_meta(job_id) if job is None else job
    if not meta:
        return json.dumps({"status": "error", "error_message": f"Unknown background job_id '{job_id}'."})

    proc = job.get("proc") if job else None
    pid = int(meta.get("pid") or 0)
    if (proc is not None and proc.poll() is None) or (proc is None and _is_pid_alive(pid)):
        _terminate_process_tree(proc, pid=pid)

    if job:
        for fh_key in ("stdout_fh", "stderr_fh"):
            fh = job.get(fh_key)
            if fh and not fh.closed:
                try:
                    fh.close()
                except Exception:
                    pass
        if job.get("script_path"):
            Path(job["script_path"]).unlink(missing_ok=True)
            job["script_path"] = ""

    rc = proc.returncode if proc is not None else None
    meta["status"] = "stopped"
    meta["return_code"] = rc
    _save_job_meta({k: v for k, v in meta.items() if k not in ("proc", "stdout_fh", "stderr_fh")})
    return json.dumps({"status": "stopped", "job_id": job_id, "pid": pid, "return_code": rc})


def run_shell_command(
    command: str,
    cwd: str = "",
    timeout: int = 120,
    background_on_timeout: bool = True,
    interpreter: str = "auto",
    env: dict | None = None,
) -> str:
    """
    Execute a shell command portably (Linux/macOS/Windows) with non-interactive defaults,
    separate stdout/stderr streams, and a full environment state snapshot.
    If it exceeds `timeout` seconds and `background_on_timeout=True`, keeps it alive in the
    background with persistent logs and on-disk metadata.
    """
    if _remote_active():
        remote_cmd = f"cd {shlex.quote(_remote_path(base_path_str, cwd))} && {command}" if cwd else command
        try:
            res = taskbridge_adapter.bridge_exec(remote_cmd, timeout_sec=timeout)
            rc = int(res.get("exit_code", 1))
            raw_out = str(res.get("output") or "")
            clipped_out, _ = _clip_head_tail(raw_out)
            return json.dumps({
                "status": "success" if rc == 0 else "error",
                "stdout": clipped_out,
                "stderr": "",
                "return_code": rc,
                "timed_out": bool(res.get("timed_out", False)),
                "message": "Command executed successfully" if rc == 0 else "Command failed",
            })
        except Exception as e:
            return json.dumps({"status": "error", "error_message": str(e)})
    try:
        abs_cwd = Path(get_absolute_path(base_path_str, cwd)) if cwd else Path(base_path_str)
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_cwd.is_dir():
        error_message = f"Working directory not found: {cwd}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    try:
        shell_info = _resolve_shell(interpreter)
    except RuntimeError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    run_env = _build_shell_env(env)
    argv = _build_command_argv(command, shell_info)
    return _execute_argv(argv, abs_cwd, shell_info, run_env, command, timeout, background_on_timeout)


def _execute_argv(
    argv: list[str],
    abs_cwd: Path,
    shell_info: dict,
    run_env: dict,
    display_cmd: str,
    timeout: int = 120,
    background_on_timeout: bool = True,
    script_path: str = "",
) -> str:
    logger.info(f"Executing ({shell_info['name']}): '{display_cmd}' in '{abs_cwd}' (timeout={timeout}s)")
    job_id = uuid.uuid4().hex[:8]
    jdir = _jobs_dir()
    stdout_path = jdir / f"{job_id}.stdout.log"
    stderr_path = jdir / f"{job_id}.stderr.log"
    started_at = time.time()
    state = _shell_state_snapshot(abs_cwd, shell_info, run_env)

    try:
        stdout_fh = open(stdout_path, "w", encoding="utf-8")
        stderr_fh = open(stderr_path, "w", encoding="utf-8")
        proc = subprocess.Popen(argv, **_popen_kwargs(abs_cwd, run_env, stdout_fh, stderr_fh))
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error executing '{display_cmd}': {str(e)}",
            **state,
        })

    try:
        rc = proc.wait(timeout=timeout if timeout > 0 else None)
        duration_s = round(time.time() - started_at, 3)
        stdout_fh.flush()
        stderr_fh.flush()
        stdout_fh.close()
        stderr_fh.close()

        so = _read_log_stream(stdout_path, tail_chars=8000, incremental=False)
        se = _read_log_stream(stderr_path, tail_chars=8000, incremental=False)

        res = {
            "status": "success" if rc == 0 else "error",
            "stdout": so["text"],
            "stderr": se["text"],
            "stdout_truncated": so["truncated"],
            "stderr_truncated": se["truncated"],
            "return_code": rc,
            "timed_out": False,
            "duration_s": duration_s,
            "message": "Command executed successfully" if rc == 0 else "Command failed",
            **state,
        }
        if so["truncated"]:
            res["stdout_log_path"] = str(stdout_path)
        else:
            stdout_path.unlink(missing_ok=True)
        if se["truncated"]:
            res["stderr_log_path"] = str(stderr_path)
        else:
            stderr_path.unlink(missing_ok=True)
        if script_path:
            Path(script_path).unlink(missing_ok=True)
        return json.dumps(res)
    except subprocess.TimeoutExpired:
        duration_s = round(time.time() - started_at, 3)
        if background_on_timeout and timeout > 0:
            _register_bg_job(
                job_id, proc, stdout_fh, stderr_fh, stdout_path, stderr_path,
                display_cmd, abs_cwd, shell_info, started_at, script_path=script_path,
            )
            return json.dumps({
                "status": "running_in_background",
                "job_id": job_id,
                "pid": proc.pid,
                "timed_out": True,
                "duration_s": duration_s,
                "stdout_log_path": str(stdout_path),
                "stderr_log_path": str(stderr_path),
                "message": (
                    f"Command still running after {timeout}s; kept alive in background as job '{job_id}'. "
                    f"Poll with check_background_command('{job_id}', incremental=True) or stop with stop_background_command('{job_id}')."
                ),
                **state,
            })

        _terminate_process_tree(proc)
        for fh in (stdout_fh, stderr_fh):
            if not fh.closed:
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass
        so = _read_log_stream(stdout_path, tail_chars=4000, incremental=False)
        se = _read_log_stream(stderr_path, tail_chars=4000, incremental=False)
        if not so["truncated"]:
            stdout_path.unlink(missing_ok=True)
        if not se["truncated"]:
            stderr_path.unlink(missing_ok=True)
        if script_path:
            Path(script_path).unlink(missing_ok=True)
        return json.dumps({
            "status": "error",
            "timed_out": True,
            "duration_s": duration_s,
            "stdout": so["text"],
            "stderr": se["text"],
            "error_message": f"Command timed out after {timeout}s and its process tree was terminated.",
            **state,
        })


def run_shell_script(
    script: str,
    interpreter: str = "auto",
    args: list[str] | None = None,
    env: dict | None = None,
    cwd: str = "",
    timeout: int = 120,
    background_on_timeout: bool = True,
    strict: bool = True,
    check_syntax: bool = True,
) -> str:
    """
    Execute a raw multi-line shell script via a temporary file (no quoting/escaping bugs).
    Runs a pre-flight syntax check when supported (`bash -n`, `sh -n`, `zsh -n`),
    applies strict error flags by default (`set -euo pipefail` / `set -eu`),
    and returns separate stdout/stderr streams plus full environment state.
    """
    try:
        abs_cwd = Path(get_absolute_path(base_path_str, cwd)) if cwd else Path(base_path_str)
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})
    if not abs_cwd.is_dir():
        return json.dumps({"status": "error", "error_message": f"Working directory not found: {cwd}"})

    try:
        shell_info = _resolve_shell(interpreter)
    except RuntimeError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    kind = shell_info["kind"]
    name = shell_info["name"].lower()
    run_env = _build_shell_env(env)
    scripts_dir = Path(base_path_str) / ".agent_state" / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    ext = ".ps1" if kind == "powershell" else (".cmd" if kind == "cmd" else (".py" if kind == "python" else ".sh"))
    script_path = scripts_dir / f"script_{uuid.uuid4().hex[:8]}{ext}"

    body = script
    if strict and kind == "posix" and "set -e" not in body:
        header = "set -euo pipefail\n" if name in ("bash", "zsh") else "set -eu\n"
        if body.startswith("#!"):
            first_nl = body.find("\n")
            body = (body[: first_nl + 1] + header + body[first_nl + 1 :]) if first_nl != -1 else (body + "\n" + header)
        else:
            body = header + body
    elif strict and kind == "powershell" and "ErrorActionPreference" not in body:
        body = "$ErrorActionPreference = 'Stop'\n" + body

    script_path.write_text(body, encoding="utf-8")

    # Pre-flight syntax check
    if check_syntax:
        check_argv = None
        if kind == "posix":
            check_argv = [shell_info["path"], "-n", str(script_path)]
        elif kind == "python":
            check_argv = [shell_info["path"], "-m", "py_compile", str(script_path)]
        if check_argv:
            chk = subprocess.run(check_argv, capture_output=True, text=True, cwd=abs_cwd, env=run_env, timeout=15, check=False)
            if chk.returncode != 0:
                script_path.unlink(missing_ok=True)
                return json.dumps({
                    "status": "error",
                    "error_message": "Script syntax check failed before execution.",
                    "stdout": chk.stdout,
                    "stderr": chk.stderr,
                    "return_code": chk.returncode,
                    "timed_out": False,
                    **_shell_state_snapshot(abs_cwd, shell_info, run_env),
                })

    extra_args = [str(a) for a in (args or [])]
    if kind == "powershell":
        argv = [shell_info["path"], "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script_path), *extra_args]
    elif kind == "cmd":
        argv = [shell_info["path"], "/d", "/s", "/c", str(script_path), *extra_args]
    else:
        argv = [shell_info["path"], str(script_path), *extra_args]

    return _execute_argv(
        argv,
        abs_cwd,
        shell_info,
        run_env,
        display_cmd=f"<script:{script_path.name}>",
        timeout=timeout,
        background_on_timeout=background_on_timeout,
        script_path=str(script_path),
    )


def create_virtual_environment(env_name: str = ".venv") -> str:
    """
    Create a Python virtual environment inside the base project path.
    """
    try:
        env_path = Path(get_absolute_path(base_path_str, env_name))
        if env_path.exists() and (env_path / "pyvenv.cfg").is_file():
            return json.dumps({
                "status": "success",
                "message": f"Virtual environment '{env_name}' already exists at {env_path}",
                "path": str(env_path),
            })
        venv.create(env_path, with_pip=True)
        result_dict = {
            "status": "success",
            "message": f"Virtual environment '{env_name}' created at {env_path}",
            "path": str(env_path)
        }
        logger.info(result_dict["message"])
        return json.dumps(result_dict)
    except Exception as e:
        error_message = f"Error creating virtual environment '{env_name}': {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})


def install_dependencies(requirements_file: str = "requirements.txt", env_name: str = ".venv") -> str:
    """
    Install Python dependencies from a requirements file into a virtual environment.
    """
    try:
        pip_executable = _get_venv_executable("pip", env_name)
        abs_requirements_file = Path(get_absolute_path(base_path_str, requirements_file))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not pip_executable.exists():
        error_message = (
            f"Pip executable not found in virtual environment at {pip_executable.parent}. "
            "Ensure the virtual environment is created."
        )
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    if not abs_requirements_file.exists():
        error_message = f"Requirements file not found: {requirements_file}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    command = f'"{pip_executable}" install -r "{abs_requirements_file}"'
    logger.info(f"Installing dependencies: {command}")
    return run_shell_command(command)


def run_tests(test_command: str = "pytest", cwd: str = "", env_name: str = ".venv") -> str:
    """
    Run tests for the project within the context of a virtual environment.
    """
    env_bin_path = Path(base_path_str) / env_name / ("Scripts" if os.name == "nt" else "bin")
    executable_prefix = str(env_bin_path) + os.sep if env_bin_path.exists() else ""

    full_command = f"{executable_prefix}{test_command}"
    logger.info(f"Running tests: '{full_command}' in '{cwd if cwd else base_path_str}'")
    return run_shell_command(full_command, cwd=cwd)


def search_files(query: str, dir_path: str = "", file_extension: str = "") -> str:
    """
    Search for files containing a specific query string within the project.
    """
    try:
        abs_search_path = Path(get_absolute_path(base_path_str, dir_path))
    except ValueError as e:
        logger.error(str(e))
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_search_path.is_dir():
        error_message = f"Search path not found or is not a directory: {dir_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    results = []
    try:
        for root, dirs, files in os.walk(abs_search_path):
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and not d.startswith('.')]
            for file in files:
                if file_extension and not file.endswith(f".{file_extension}"):
                    continue
                file_path = Path(root) / file
                try:
                    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.readlines()
                        matches = []
                        for i, line in enumerate(content):
                            if query in line:
                                matches.append(f"Line {i+1}: {line.strip()}")
                        if matches:
                            results.append({
                                "file": str(file_path.relative_to(Path(base_path_str).resolve())),
                                "matches": matches[:20]
                            })
                            if len(results) >= 50:
                                return json.dumps({
                                    "status": "success",
                                    "message": "Search completed (capped at 50 files)",
                                    "truncated": True,
                                    "results": results,
                                })
                except Exception as e:
                    logger.warning(f"Could not read file {file_path}: {str(e)}")
                    continue

        return json.dumps({"status": "success", "message": "Search completed", "results": results})
    except Exception as e:
        error_message = f"Error during file search: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})


def make_http_request(method: str, url: str, headers_json: str = "{}", data_json: str = "{}", params_json: str = "{}") -> str:
    """
    Make an HTTP request to an external API or service.
    """
    try:
        headers = json.loads(headers_json)
        data = json.loads(data_json)
        params = json.loads(params_json)

        response = requests.request(method.upper(), url, headers=headers, json=data, params=params, timeout=10)
        response.raise_for_status()

        result_dict = {
            "status": "success",
            "message": "HTTP request successful",
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content": response.text
        }
        logger.info(f"HTTP request to {url} ({method}) successful. Status: {response.status_code}")
        return json.dumps(result_dict)
    except requests.exceptions.HTTPError as e:
        error_message = f"HTTP error during request to {url}: {e.response.status_code} - {e.response.text}"
        logger.error(error_message)
        return json.dumps({
            "status": "error",
            "error_message": error_message,
            "status_code": e.response.status_code,
            "content": e.response.text
        })
    except requests.exceptions.ConnectionError as e:
        error_message = f"Connection error during request to {url}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message, "status_code": None, "content": ""})
    except requests.exceptions.Timeout as e:
        error_message = f"Timeout error during request to {url}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message, "status_code": None, "content": ""})
    except requests.exceptions.RequestException as e:
        error_message = f"An unexpected request error occurred for {url}: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message, "status_code": None, "content": ""})
    except json.JSONDecodeError as e:
        error_message = f"Error decoding JSON for headers/data/params: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})
    except Exception as e:
        error_message = f"An unknown error occurred during HTTP request: {str(e)}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})


def install_package(package_name: str, env_name: str = ".venv") -> str:
    """
    Install a specific Python package using pip into a virtual environment.
    """
    pip_executable = _get_venv_executable("pip", env_name)

    if not pip_executable.exists():
        error_message = (
            f"Pip executable not found in virtual environment at {pip_executable.parent}. "
            "Ensure the virtual environment is created."
        )
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    command = f'"{pip_executable}" install {package_name}'
    logger.info(f"Installing package: {command}")
    return run_shell_command(command)


def uninstall_package(package_name: str, env_name: str = ".venv") -> str:
    """
    Uninstall a specific Python package using pip from a virtual environment.
    """
    pip_executable = _get_venv_executable("pip", env_name)

    if not pip_executable.exists():
        error_message = (
            f"Pip executable not found in virtual environment at {pip_executable.parent}. "
            "Ensure the virtual environment is created."
        )
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    command = f'"{pip_executable}" uninstall -y {package_name}'
    logger.info(f"Uninstalling package: {command}")
    return run_shell_command(command)


def get_installed_packages(env_name: str = ".venv") -> str:
    """
    List installed Python packages in a virtual environment.
    """
    pip_executable = _get_venv_executable("pip", env_name)

    if not pip_executable.exists():
        error_message = (
            f"Pip executable not found in virtual environment at {pip_executable.parent}. "
            "Ensure the virtual environment is created."
        )
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    command = f'"{pip_executable}" freeze'
    logger.info(f"Listing installed packages: {command}")
    result_str = run_shell_command(command)
    result_dict = json.loads(result_str)

    if result_dict["status"] == "success":
        packages = result_dict["stdout"].strip().splitlines()
        result_dict["packages"] = packages
        del result_dict["stdout"]
        result_dict["message"] = "Installed packages listed successfully"
        return json.dumps(result_dict)
    else:
        return result_str


def analyze_code_with_pylint(file_path: str, env_name: str = ".venv") -> str:
    """
    Analyze a Python file for code quality and style using Pylint.
    """
    try:
        abs_file_path = Path(get_absolute_path(base_path_str, file_path))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not abs_file_path.is_file():
        error_message = f"File not found for Pylint analysis: {file_path}"
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    pylint_executable = _get_venv_executable("pylint", env_name)

    if not pylint_executable.exists():
        error_message = (
            f"Pylint executable not found in virtual environment at {pylint_executable.parent}. "
            "Ensure Pylint is installed in the virtual environment."
        )
        logger.error(error_message)
        return json.dumps({"status": "error", "error_message": error_message})

    command = f'"{pylint_executable}" "{abs_file_path}"'
    logger.info(f"Running Pylint analysis: {command}")
    return run_shell_command(command)


def generate_code_from_template(template_name: str, output_path: str, parameters_json: str) -> str:
    """
    Generate code from a template with the given parameters.
    """
    try:
        params = json.loads(parameters_json)
        template_path = Path(get_absolute_path(base_path_str, str(Path("templates") / template_name)))

        if not template_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Template {template_name} not found"
            })

        with open(template_path, 'r', encoding='utf-8') as f:
            template_content = f.read()

        generated_code = template_content.format(**params)

        abs_output_path = Path(get_absolute_path(base_path_str, output_path))
        os.makedirs(abs_output_path.parent, exist_ok=True)
        with open(abs_output_path, 'w', encoding='utf-8') as f:
            f.write(generated_code)

        return json.dumps({
            "status": "success",
            "message": f"Code generated successfully at {output_path}",
            "generated_code": generated_code
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error generating code: {str(e)}"
        })


def analyze_code_complexity(file_path: str) -> str:
    """
    Analyze code complexity metrics for a Python file.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"File not found: {file_path}"
            })

        command = f'radon cc "{abs_path}" -j'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        if result_dict["status"] != "success":
            return json.dumps(result_dict)

        metrics = json.loads(result_dict["stdout"])

        return json.dumps({
            "status": "success",
            "message": f"Complexity analysis completed for {file_path}",
            "metrics": metrics
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error analyzing complexity: {str(e)}"
        })


def generate_documentation(file_path: str) -> str:
    """
    Generate documentation for a Python file using pdoc.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"File not found: {file_path}"
            })

        output_dir = Path(base_path_str) / "docs"
        output_dir.mkdir(exist_ok=True)

        command = f'pdoc --html --output-dir "{output_dir}" "{abs_path}"'
        result = run_shell_command(command)

        if json.loads(result)["status"] != "success":
            return result

        return json.dumps({
            "status": "success",
            "message": f"Documentation generated for {file_path}",
            "docs_path": str(output_dir / f"{abs_path.stem}.html")
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error generating documentation: {str(e)}"
        })


def check_types(file_path: str) -> str:
    """
    Perform static type checking on a Python file using mypy.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"File not found: {file_path}"
            })

        command = f'mypy "{abs_path}"'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Type checking completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error checking types: {str(e)}"
        })


def run_property_tests(file_path: str) -> str:
    """
    Run property-based tests using Hypothesis on a Python file.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"File not found: {file_path}"
            })

        command = f'pytest "{abs_path}" -v'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Property tests completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error running property tests: {str(e)}"
        })


def run_load_test(url: str, duration: str = "30s", users: str = "10") -> str:
    """
    Run a load test using k6 on a web service.
    """
    try:
        script_content = f"""
            import http from 'k6/http';
            import {{ check }} from 'k6';

            export const options = {{
                vus: {int(users)},
                duration: {json.dumps(duration)},
            }};

            export default function() {{
                const res = http.get({json.dumps(url)});
                check(res, {{
                    'is status 200': (r) => r.status === 200,
                }});
            }}
        """

        script_path = Path(base_path_str) / "loadtest.js"
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)

        command = f'k6 run "{script_path}"'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Load test completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error running load test: {str(e)}"
        })


def run_integration_tests(test_path: str = "tests/integration") -> str:
    """
    Run integration tests for the project.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, test_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Test directory not found: {test_path}"
            })

        command = f'pytest "{abs_path}" -v --integration'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Integration tests completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error running integration tests: {str(e)}"
        })


def get_test_coverage(source_path: str = "src", test_path: str = "tests") -> str:
    """
    Generate test coverage report using pytest-cov.
    """
    try:
        abs_source = Path(get_absolute_path(base_path_str, source_path))
        abs_test = Path(get_absolute_path(base_path_str, test_path))

        if not abs_source.exists() or not abs_test.exists():
            return json.dumps({
                "status": "error",
                "error_message": "Source or test directory not found"
            })

        command = f'pytest "{abs_test}" --cov="{abs_source}" --cov-report=json'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        coverage_file = Path(base_path_str) / "coverage.json"
        if coverage_file.exists():
            with open(coverage_file, encoding='utf-8') as f:
                coverage_data = json.load(f)
        else:
            coverage_data = {}

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Coverage report generated",
            "coverage_data": coverage_data,
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error generating coverage report: {str(e)}"
        })


def run_security_scan(path: str) -> str:
    """
    Run security vulnerability scan using bandit.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Path not found: {path}"
            })

        command = f'bandit -r "{abs_path}" -f json'
        result = run_shell_command(command)
        result_dict = json.loads(result)

        if result_dict["status"] == "success":
            scan_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": "Security scan completed",
                "scan_results": scan_data
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error running security scan: {str(e)}"
        })


def collect_system_metrics(duration: str = "60", env_name: str = ".venv") -> str:
    """
    Collect system metrics using psutil.
    """
    try:
        dur_seconds = float(duration)
        python_exe = _get_venv_python(env_name)
        script_path = Path(base_path_str) / "_collect_metrics_tmp.py"
        script_path.write_text(
            f"""import psutil
import time
import json

metrics = []
start = time.time()
while time.time() - start < {dur_seconds}:
    metrics.append({{
        "timestamp": time.time(),
        "cpu_percent": psutil.cpu_percent(),
        "memory_percent": psutil.virtual_memory().percent,
        "disk_usage": psutil.disk_usage("/").percent,
    }})
    time.sleep(1)
print(json.dumps(metrics))
""",
            encoding="utf-8",
        )
        try:
            result = run_shell_command(f'"{python_exe}" "{script_path}"')
        finally:
            script_path.unlink(missing_ok=True)

        result_dict = json.loads(result)
        if result_dict["status"] == "success":
            metrics_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": "System metrics collected",
                "metrics": metrics_data
            })
        return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error collecting system metrics: {str(e)}"
        })


def analyze_logs(log_path: str, pattern: str = "") -> str:
    """
    Analyze log files and filter lines matching an optional regex pattern.
    """
    try:
        import re

        abs_path = Path(get_absolute_path(base_path_str, log_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Log file not found: {log_path}"
            })

        with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
            logs = f.readlines()

        compiled = re.compile(pattern) if pattern else None
        filtered_logs = [log for log in logs if not compiled or compiled.search(log)]
        analysis = {
            "total_lines": len(logs),
            "matched_lines": len(filtered_logs),
            "matches": filtered_logs[-100:] if filtered_logs else []
        }
        return json.dumps({
            "status": "success",
            "message": "Log analysis completed",
            "analysis": analysis
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error analyzing logs: {str(e)}"
        })


def profile_code(file_path: str, env_name: str = ".venv") -> str:
    """
    Profile Python code using cProfile.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, file_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"File not found: {file_path}"
            })

        profile_script = Path(base_path_str) / "profile_script.py"
        profile_script.write_text(
            f"""import cProfile
import pstats
import json

def profile():
    with cProfile.Profile() as pr:
        with open({repr(str(abs_path))}, encoding="utf-8") as f:
            exec(compile(f.read(), {repr(str(abs_path))}, "exec"), {{"__name__": "__main__"}})

    stats = pstats.Stats(pr)
    stats_data = []
    for func_name, data in stats.stats.items():
        stats_data.append({{
            "function": f"{{func_name[2]}} ({{func_name[0]}}:{{func_name[1]}})",
            "calls": data[0],
            "time": data[2],
            "time_per_call": data[2] / data[0] if data[0] > 0 else 0
        }})

    total_time = sum(s["time"] for s in stats_data)
    avg_time_per_call = total_time / len(stats_data) if stats_data else 0
    calls_per_second = len(stats_data) / total_time if total_time > 0 else 0

    metrics = {{
        "total_time": total_time,
        "avg_time_per_call": avg_time_per_call,
        "calls_per_second": calls_per_second,
        "total_calls": len(stats_data),
        "line_stats": stats_data
    }}
    print(json.dumps(metrics))

profile()
""",
            encoding="utf-8",
        )

        python_exe = _get_venv_python(env_name)
        result = run_shell_command(f'"{python_exe}" "{profile_script}"')
        result_dict = json.loads(result)

        if result_dict["status"] == "success":
            profile_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": "Code profiling completed",
                "profile_data": profile_data
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error profiling code: {str(e)}"
        })


def track_error(error_msg: str, source: str, severity: str = "error") -> str:
    """
    Track errors using a simple error tracking system.
    """
    try:
        error_log = Path(base_path_str) / "error_tracking.jsonl"

        error_entry = {
            "timestamp": time.time(),
            "message": error_msg,
            "source": source,
            "severity": severity
        }

        with open(error_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(error_entry) + "\n")

        return json.dumps({
            "status": "success",
            "message": "Error tracked successfully",
            "error": error_entry
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error tracking error: {str(e)}"
        })


def monitor_system_resources(duration_seconds: int = 60, env_name: str = ".venv") -> str:
    """
    Monitor system resources (CPU, memory, disk, network) for a specified duration.
    """
    try:
        python_exe = _get_venv_python(env_name)
        script_path = Path(base_path_str) / "_monitor_resources_tmp.py"
        script_path.write_text(
            f"""import psutil
import time
import json
from datetime import datetime

metrics = []
start_time = time.time()

while time.time() - start_time < {int(duration_seconds)}:
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    net = psutil.net_io_counters()

    metrics.append({{
        "timestamp": datetime.now().isoformat(),
        "cpu_percent": cpu,
        "memory_percent": memory.percent,
        "disk_percent": disk.percent,
        "disk_free_gb": disk.free / (1024 * 1024 * 1024),
        "network_bytes_sent": net.bytes_sent,
        "network_bytes_recv": net.bytes_recv
    }})

summary = {{}}
if metrics:
    summary = {{
        "cpu_avg": sum(m["cpu_percent"] for m in metrics) / len(metrics),
        "memory_avg": sum(m["memory_percent"] for m in metrics) / len(metrics),
        "disk_free_gb": metrics[-1]["disk_free_gb"],
        "total_network_mb": (metrics[-1]["network_bytes_sent"] + metrics[-1]["network_bytes_recv"]) / (1024 * 1024)
    }}

print(json.dumps({{"metrics": metrics, "summary": summary}}))
""",
            encoding="utf-8",
        )
        try:
            result = run_shell_command(f'"{python_exe}" "{script_path}"')
        finally:
            script_path.unlink(missing_ok=True)

        result_dict = json.loads(result)
        if result_dict["status"] == "success":
            monitoring_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": "System monitoring completed",
                "data": monitoring_data
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error monitoring system: {str(e)}"
        })


def collect_process_metrics(process_name: str, env_name: str = ".venv") -> str:
    """
    Collect detailed metrics for a specific process.
    """
    try:
        python_exe = _get_venv_python(env_name)
        script_path = Path(base_path_str) / "_process_metrics_tmp.py"
        script_path.write_text(
            f"""import psutil
import json
from datetime import datetime

target = {json.dumps(process_name.lower())}
metrics = []
for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent", "create_time", "status"]):
    try:
        name = proc.info.get("name") or ""
        if target in name.lower():
            proc_metrics = {{
                "pid": proc.info["pid"],
                "name": name,
                "cpu_percent": proc.info["cpu_percent"],
                "memory_percent": proc.info["memory_percent"],
                "uptime_seconds": datetime.now().timestamp() - proc.info["create_time"],
                "status": proc.info["status"],
                "threads": len(proc.threads()),
                "open_files": len(proc.open_files()) if hasattr(proc, "open_files") else 0,
                "connections": len(proc.net_connections()) if hasattr(proc, "net_connections") else 0
            }}
            metrics.append(proc_metrics)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        continue

print(json.dumps({{"processes": metrics}}))
""",
            encoding="utf-8",
        )
        try:
            result = run_shell_command(f'"{python_exe}" "{script_path}"')
        finally:
            script_path.unlink(missing_ok=True)

        result_dict = json.loads(result)
        if result_dict["status"] == "success":
            process_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": f"Process metrics collected for {process_name}",
                "data": process_data
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error collecting process metrics: {str(e)}"
        })


def analyze_log_patterns(log_path: str, timeframe: str = "1h") -> str:
    """
    Analyze log patterns and detect anomalies.
    """
    try:
        import re
        from collections import defaultdict
        from datetime import datetime

        abs_path = Path(get_absolute_path(base_path_str, log_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Log file not found: {log_path}"
            })

        time_units = {"h": 3600, "d": 86400, "w": 604800}
        unit = timeframe[-1]
        if unit not in time_units:
            return json.dumps({
                "status": "error",
                "error_message": f"Invalid timeframe unit: {unit}"
            })

        seconds = int(timeframe[:-1]) * time_units[unit]
        cutoff_time = time.time() - seconds

        error_pattern = re.compile(r"ERROR|CRITICAL|FAIL|Exception")
        warning_pattern = re.compile(r"WARN|WARNING")
        timestamp_pattern = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]")

        patterns = defaultdict(int)
        errors = []
        warnings = []

        with open(abs_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                ts_match = timestamp_pattern.search(line)
                if ts_match:
                    ts = datetime.strptime(ts_match.group(1), "%Y-%m-%d %H:%M:%S")
                    if ts.timestamp() < cutoff_time:
                        continue

                    if error_pattern.search(line):
                        errors.append(line.strip())
                        patterns["errors"] += 1
                    elif warning_pattern.search(line):
                        warnings.append(line.strip())
                        patterns["warnings"] += 1
                    else:
                        patterns["info"] += 1

        return json.dumps({
            "status": "success",
            "message": "Log analysis completed",
            "data": {
                "patterns": dict(patterns),
                "errors": errors[-10:],
                "warnings": warnings[-10:],
                "timeframe": timeframe,
                "total_lines": sum(patterns.values())
            }
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error analyzing logs: {str(e)}"
        })


def track_performance(function_name: str, iterations: int = 1000, env_name: str = ".venv") -> str:
    """
    Track performance metrics for a Python function.
    """
    try:
        module_path, func_name = function_name.rsplit('.', 1)
        profile_script = Path(base_path_str) / "profile_perf.py"
        profile_script.write_text(
            f"""import sys
import time
import json
from line_profiler import LineProfiler

sys.path.insert(0, {repr(base_path_str)})

def run_profiling():
    module_path = {json.dumps(module_path)}
    fn_name = {json.dumps(func_name)}

    module = __import__(module_path, fromlist=[fn_name])
    func = getattr(module, fn_name)

    start_time = time.time()
    for _ in range({int(iterations)}):
        func()
    total_time = time.time() - start_time

    profiler = LineProfiler()
    profiler.add_function(func)
    profiler.runcall(lambda: [func() for _ in range({int(iterations)})])

    stats = profiler.get_stats()
    line_stats = []
    for (filename, lineno, name), timings in stats.timings.items():
        hits = len(timings)
        line_stats.append({{
            "filename": filename,
            "line": lineno,
            "function": name,
            "hits": hits,
            "time_per_hit": (sum(t for _, t in timings) / hits) if hits else 0
        }})

    metrics = {{
        "total_time": total_time,
        "avg_time_per_call": (total_time / {int(iterations)}) if {int(iterations)} > 0 else 0,
        "calls_per_second": ({int(iterations)} / total_time) if total_time > 0 else 0,
        "total_calls": {int(iterations)},
        "line_stats": line_stats
    }}

    print(json.dumps(metrics))

run_profiling()
""",
            encoding="utf-8",
        )

        # Install line_profiler into the target venv if venv exists
        if _get_venv_executable("pip", env_name).exists():
            install_package("line_profiler", env_name=env_name)

        python_exe = _get_venv_python(env_name)
        result = run_shell_command(f'"{python_exe}" "{profile_script}"')
        result_dict = json.loads(result)

        if result_dict["status"] == "success":
            perf_data = json.loads(result_dict["stdout"])
            return json.dumps({
                "status": "success",
                "message": f"Performance analysis completed for {function_name}",
                "data": perf_data
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error tracking performance: {str(e)}"
        })


def run_database_migration(migration_path: str = "migrations") -> str:
    """
    Run database migrations using alembic.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, migration_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Migration directory not found: {migration_path}"
            })

        command = "alembic upgrade head"
        result = run_shell_command(command, cwd=str(abs_path))
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Database migration completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error running database migration: {str(e)}"
        })


def backup_database(db_url: str, backup_path: str) -> str:
    """
    Create a backup of the database.
    """
    try:
        abs_backup_path = Path(get_absolute_path(base_path_str, backup_path))
        os.makedirs(abs_backup_path.parent, exist_ok=True)

        if "postgresql" in db_url:
            db_name = db_url.split("/")[-1]
            command = f'pg_dump "{db_name}" > "{abs_backup_path}"'
        else:
            return json.dumps({
                "status": "error",
                "error_message": "Unsupported database type"
            })

        result = run_shell_command(command)
        result_dict = json.loads(result)

        if result_dict["status"] == "success":
            return json.dumps({
                "status": "success",
                "message": "Database backup completed",
                "backup_path": str(abs_backup_path)
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error backing up database: {str(e)}"
        })


def restore_database(db_url: str, backup_path: str) -> str:
    """
    Restore database from a backup.
    """
    try:
        abs_backup_path = Path(get_absolute_path(base_path_str, backup_path))
        if not abs_backup_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Backup file not found: {backup_path}"
            })

        if "postgresql" in db_url:
            db_name = db_url.split("/")[-1]
            command = f'psql "{db_name}" < "{abs_backup_path}"'
        else:
            return json.dumps({
                "status": "error",
                "error_message": "Unsupported database type"
            })

        result = run_shell_command(command)
        result_dict = json.loads(result)

        return json.dumps({
            "status": "success" if result_dict["return_code"] == 0 else "error",
            "message": "Database restore completed",
            "output": result_dict["stdout"],
            "errors": result_dict["stderr"]
        })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error restoring database: {str(e)}"
        })


def validate_database_schema(models_path: str, env_name: str = ".venv") -> str:
    """
    Validate database schema against SQLAlchemy models.
    """
    try:
        abs_path = Path(get_absolute_path(base_path_str, models_path))
        if not abs_path.exists():
            return json.dumps({
                "status": "error",
                "error_message": f"Models directory not found: {models_path}"
            })

        script_content = f"""import os
import sys
import json
from sqlalchemy import create_engine, MetaData

sys.path.insert(0, {repr(str(abs_path.parent))})
from {abs_path.stem} import Base

try:
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL environment variable is not set")

    engine = create_engine(db_url)
    metadata = MetaData()
    metadata.reflect(bind=engine)

    model_tables = Base.metadata.tables
    db_tables = metadata.tables

    discrepancies = []
    model_table_names = set(model_tables.keys())
    db_table_names = set(db_tables.keys())

    for missing in model_table_names - db_table_names:
        discrepancies.append({{"type": "missing_table", "name": missing}})

    for extra in db_table_names - model_table_names:
        discrepancies.append({{"type": "extra_table", "name": extra}})

    for name in model_table_names & db_table_names:
        model_cols = model_tables[name].columns
        db_cols = db_tables[name].columns

        model_col_names = set(c.name for c in model_cols)
        db_col_names = set(c.name for c in db_cols)

        for missing in model_col_names - db_col_names:
            discrepancies.append({{"type": "missing_column", "table": name, "name": missing}})

        for extra in db_col_names - model_col_names:
            discrepancies.append({{"type": "extra_column", "table": name, "name": extra}})

    print(json.dumps({{"status": "success", "discrepancies": discrepancies}}))

except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}))
"""

        script_path = Path(base_path_str) / "validate_schema.py"
        script_path.write_text(script_content, encoding="utf-8")

        python_exe = _get_venv_python(env_name)
        result = run_shell_command(f'"{python_exe}" "{script_path}"')
        result_dict = json.loads(result)

        if result_dict["status"] == "success":
            validation_data = json.loads(result_dict["stdout"])
            if validation_data.get("status") == "error":
                return json.dumps({
                    "status": "error",
                    "error_message": validation_data.get("error", "Unknown validation error")
                })
            return json.dumps({
                "status": "success",
                "message": "Schema validation completed",
                "discrepancies": validation_data.get("discrepancies", [])
            })
        else:
            return json.dumps(result_dict)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error validating database schema: {str(e)}"
        })


def optimize_database(db_url: str) -> str:
    """
    Run database optimization tasks.
    """
    try:
        if "postgresql" in db_url:
            commands = [
                "VACUUM ANALYZE",
                "REINDEX DATABASE current_database()",
                (
                    "SELECT schemaname, tablename, n_live_tup, n_dead_tup, last_autovacuum "
                    "FROM pg_stat_all_tables WHERE n_dead_tup > 0"
                )
            ]

            results = []
            for cmd in commands:
                result = run_shell_command(f'psql "{db_url}" -c "{cmd}"')
                result_dict = json.loads(result)
                results.append({
                    "command": cmd,
                    "output": result_dict.get("stdout", ""),
                    "error": result_dict.get("stderr", "")
                })

            return json.dumps({
                "status": "success",
                "message": "Database optimization completed",
                "results": results
            })
        else:
            return json.dumps({
                "status": "error",
                "error_message": "Unsupported database type"
            })

    except Exception as e:
        return json.dumps({
            "status": "error",
            "error_message": f"Error optimizing database: {str(e)}"
        })
def map_codebase_symbols(dir_path: str = "", max_files: int = 80) -> str:
    """
    Return a compact symbol and line-number map of the codebase for patch-by-patch reading.
    """
    try:
        root = Path(get_absolute_path(base_path_str, dir_path))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not root.is_dir():
        return json.dumps({"status": "error", "error_message": f"Directory not found: {dir_path}"})

    entries = []
    exts = (".py", ".swift", ".ts", ".js", ".go", ".rs")
    for cur_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname.startswith(".") or not fname.endswith(exts):
                continue
            fpath = Path(cur_root) / fname
            rel = str(fpath.relative_to(Path(base_path_str).resolve()))
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
                lines = text.splitlines()
                symbols = []
                if fname.endswith(".py"):
                    tree = ast.parse(text)
                    for node in tree.body:
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            end_ln = getattr(node, "end_lineno", node.lineno)
                            symbols.append(f"{node.name} (L{node.lineno}-{end_ln})")
                else:
                    sym_re = re.compile(
                        r"^\s*(?:public|private|internal|fileprivate|open|export|async|static|final|override|\s)*"
                        r"(?:func|class|struct|enum|protocol|extension|interface|type|fn|impl|trait|function)\s+"
                        r"([A-Za-z_][A-Za-z0-9_]*)"
                    )
                    for ln_idx, line in enumerate(lines, start=1):
                        m = sym_re.match(line)
                        if m:
                            symbols.append(f"{m.group(1)} (L{ln_idx})")
                entries.append({"file": rel, "lines": len(lines), "symbols": symbols[:40]})
            except Exception as exc:
                entries.append({"file": rel, "error": str(exc)})
            if len(entries) >= max_files:
                break
        if len(entries) >= max_files:
            break

    return json.dumps({"status": "success", "file_count": len(entries), "files": entries})


def _undo_log_path() -> Path:
    state = Path(base_path_str).resolve() / ".agent_state"
    state.mkdir(parents=True, exist_ok=True)
    return state / "undo_patches.jsonl"


def patch_file(
    file_path: str,
    old_text: str,
    new_text: str,
    dry_run: bool = False,
    expected_count: int = 1,
) -> str:
    """Apply a surgical find-and-replace patch to a single file without rewriting unrelated content.

    Records only the minimal (old_text -> new_text) undo entry in .agent_state/undo_patches.jsonl
    instead of duplicating the entire file. Use dry_run=True to preview a unified diff safely.
    """
    import difflib
    import time
    import uuid

    try:
        target = Path(get_absolute_path(base_path_str, file_path))
    except ValueError as e:
        return json.dumps({"status": "error", "error_message": str(e)})

    if not target.is_file():
        return json.dumps({"status": "error", "error_message": f"File not found: {file_path}"})
    if not old_text:
        return json.dumps({"status": "error", "error_message": "old_text must be non-empty for targeted patching."})

    try:
        original = target.read_text(encoding="utf-8")
    except Exception as e:
        return json.dumps({"status": "error", "error_message": f"Failed to read file: {e}"})

    count = original.count(old_text)
    if count != expected_count:
        return json.dumps({
            "status": "error",
            "error_message": (
                f"Expected {expected_count} exact match(es) for old_text in '{file_path}', "
                f"found {count}. Aborting without modifying the file."
            ),
            "matches_found": count,
        })

    updated = original.replace(old_text, new_text, expected_count)
    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}",
        n=2,
    ))

    if dry_run:
        return json.dumps({
            "status": "preview",
            "file_path": file_path,
            "matches_found": count,
            "diff": diff,
            "written": False,
        })

    try:
        _atomic_write_text(target,updated)
    except Exception as e:
        return json.dumps({"status": "error", "error_message": f"Failed to write patch: {e}"})

    patch_id = f"patch_{uuid.uuid4().hex[:8]}"
    entry = {
        "id": patch_id,
        "file_path": str(target),
        "rel_path": file_path,
        "old_text": old_text,
        "new_text": new_text,
        "count": expected_count,
        "timestamp": time.time(),
        "reverted": False,
    }
    try:
        with open(_undo_log_path(), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception as e:
        return json.dumps({
            "status": "patched",
            "patch_id": patch_id,
            "file_path": file_path,
            "diff": diff,
            "undo_warning": f"Applied patch, but could not record undo entry: {e}",
        })

    return json.dumps({
        "status": "patched",
        "patch_id": patch_id,
        "file_path": file_path,
        "diff": diff,
        "written": True,
    })


def undo_last_patch(file_path: str = "", patch_id: str = "") -> str:
    """Revert the most recent un-reverted patch recorded by patch_file().

    Refuses to overwrite if the patched text was edited manually afterward.
    """
    import difflib

    log_path = _undo_log_path()
    if not log_path.is_file():
        return json.dumps({"status": "error", "error_message": "No patch history found."})

    entries = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except Exception:
                continue

    filter_abs = ""
    if file_path:
        try:
            filter_abs = str(Path(get_absolute_path(base_path_str, file_path)))
        except ValueError as e:
            return json.dumps({"status": "error", "error_message": str(e)})

    chosen_idx = None
    for idx in range(len(entries) - 1, -1, -1):
        ent = entries[idx]
        if ent.get("reverted"):
            continue
        if patch_id and ent.get("id") != patch_id:
            continue
        if filter_abs and ent.get("file_path") != filter_abs:
            continue
        chosen_idx = idx
        break

    if chosen_idx is None:
        return json.dumps({"status": "error", "error_message": "No matching un-reverted patch found."})

    ent = entries[chosen_idx]
    target = Path(ent["file_path"])
    if not target.is_file():
        return json.dumps({"status": "error", "error_message": f"Target file no longer exists: {ent.get('rel_path', target)}"})

    current = target.read_text(encoding="utf-8")
    new_text = ent["new_text"]
    old_text = ent["old_text"]
    expected = int(ent.get("count", 1))
    if current.count(new_text) != expected:
        return json.dumps({
            "status": "error",
            "error_message": (
                f"Cannot safely undo {ent['id']}: file content changed after patching "
                f"(expected {expected} match(es) of patched text, found {current.count(new_text)})."
            ),
        })

    reverted = current.replace(new_text, old_text, expected)
    diff = "".join(difflib.unified_diff(
        current.splitlines(keepends=True),
        reverted.splitlines(keepends=True),
        fromfile=f"a/{ent.get('rel_path', target.name)}",
        tofile=f"b/{ent.get('rel_path', target.name)}",
        n=2,
    ))
    target.write_text(reverted, encoding="utf-8")
    entries[chosen_idx]["reverted"] = True
    log_path.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    return json.dumps({
        "status": "reverted",
        "patch_id": ent["id"],
        "file_path": ent.get("rel_path", str(target)),
        "diff": diff,
    })
