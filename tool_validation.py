"""
Runtime & Schema-Safe Tool Argument Validation and Coercion for ADK Agents.

Prevents bad tool calling errors from local/cloud LLMs (e.g., Gemma-4 via LiteLLM)
by:
1. Coercing common LLM type mismatches (`"120"` -> `120`, `"false"` -> `False`,
   `dict`/`list` -> JSON `str` for `*_json` params, `"a, b"` -> `["a", "b"]`,
   `"null"`/`"None"` -> `None`).
2. Validating that `*_json` string parameters contain valid JSON before tool
   execution, returning structured errors instead of uncaught `JSONDecodeError`.
3. Stripping hallucinated/unexpected keyword arguments instead of raising
   `TypeError: unexpected keyword argument`.
4. Returning structured, actionable error payloads when required arguments are
   missing or values cannot be coerced, matching the tool's return type (`dict`
   or JSON `str`).
5. Providing both a function wrapper (`wrap_tool` / `wrap_tools`) that preserves
   `__signature__` and `__annotations__` for ADK schema generation, and an
   ADK-compatible `before_tool_callback` (`strict_before_tool_callback`).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile

from functools import wraps
import inspect
import json
import logging
import os
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

logger = logging.getLogger("agent.tool_validation")

_NULL_STRINGS = {"null", "none", "nil", "undefined"}
_TRUE_STRINGS = {"true", "1", "yes", "y", "on"}
_FALSE_STRINGS = {"false", "0", "no", "n", "off"}


def _is_none_type(tp: Any) -> bool:
    return tp is type(None)


def _unwrap_annotated(tp: Any) -> Any:
    """Unwrap `Annotated[T, ...]` recursively to `T`."""
    while get_origin(tp) is Annotated:
        args = get_args(tp)
        if not args:
            break
        tp = args[0]
    return tp


def _unwrap_optional(tp: Any) -> Tuple[Any, bool]:
    """Return `(inner_type, is_optional)` for `Optional[T]` / `Union[T, None]`."""
    tp = _unwrap_annotated(tp)
    origin = get_origin(tp)
    if origin is Union:
        args = get_args(tp)
        non_none = [a for a in args if not _is_none_type(a)]
        is_opt = len(non_none) < len(args)
        if len(non_none) == 1:
            return _unwrap_annotated(non_none[0]), is_opt
        return tp, is_opt
    return tp, False


def _format_type_name(tp: Any) -> str:
    if tp is inspect.Parameter.empty or tp is Any:
        return "any"
    inner, is_opt = _unwrap_optional(tp)
    origin = get_origin(inner)
    if origin in (list, List):
        elem_args = get_args(inner)
        elem = _format_type_name(elem_args[0]) if elem_args else "any"
        name = f"list[{elem}]"
    elif origin in (dict, Dict):
        name = "dict"
    elif origin is Literal:
        vals = ", ".join(repr(v) for v in get_args(inner))
        name = f"Literal[{vals}]"
    elif hasattr(inner, "__name__"):
        name = inner.__name__
    else:
        name = str(inner)
    return f"Optional[{name}]" if is_opt else name


def _coerce_bool(value: Any, param_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _TRUE_STRINGS:
            return True
        if low in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"Parameter '{param_name}' expects a boolean (true/false), got {value!r}."
    )


def _coerce_int(value: Any, param_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(
            f"Parameter '{param_name}' expects an integer, got boolean {value!r}."
        )
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError(
            f"Parameter '{param_name}' expects an integer, got non-integer float {value!r}."
        )
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            try:
                fval = float(text)
                if fval.is_integer():
                    return int(fval)
            except ValueError:
                pass
    raise ValueError(
        f"Parameter '{param_name}' expects an integer, got {value!r}."
    )


def _coerce_float(value: Any, param_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(
            f"Parameter '{param_name}' expects a number, got boolean {value!r}."
        )
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            pass
    raise ValueError(
        f"Parameter '{param_name}' expects a float, got {value!r}."
    )


def _coerce_str(value: Any, param_name: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return str(value)


def _coerce_list(value: Any, elem_type: Any, param_name: str) -> List[Any]:
    items: List[Any]
    if isinstance(value, list):
        items = list(value)
    elif isinstance(value, (tuple, set)):
        items = list(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    items = parsed
                else:
                    items = [parsed]
            except json.JSONDecodeError:
                items = [p.strip() for p in text.split(",") if p.strip()]
        elif "," in text:
            items = [p.strip() for p in text.split(",") if p.strip()]
        else:
            items = [text]
    else:
        raise ValueError(
            f"Parameter '{param_name}' expects a list, got {type(value).__name__} ({value!r})."
        )

    if elem_type is Any or elem_type is inspect.Parameter.empty:
        return items
    return [_coerce_value(item, elem_type, f"{param_name}[]") for item in items]


def _coerce_dict(value: Any, param_name: str) -> Dict[Any, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise ValueError(
        f"Parameter '{param_name}' expects a JSON object/dict, got {value!r}."
    )


def _coerce_value(value: Any, annotation: Any, param_name: str) -> Any:
    if annotation is Any or annotation is inspect.Parameter.empty:
        return value

    inner, is_opt = _unwrap_optional(annotation)

    if value is None:
        if is_opt:
            return None
        raise ValueError(
            f"Parameter '{param_name}' cannot be null (expected {_format_type_name(annotation)})."
        )

    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        if is_opt:
            return None

    origin = get_origin(inner)
    if inner is bool:
        return _coerce_bool(value, param_name)
    if inner is int:
        return _coerce_int(value, param_name)
    if inner is float:
        return _coerce_float(value, param_name)
    if inner is str:
        return _coerce_str(value, param_name)
    if inner is list or origin is list:
        elem_args = get_args(inner)
        elem_type = elem_args[0] if elem_args else Any
        return _coerce_list(value, elem_type, param_name)
    if inner is dict or origin is dict:
        return _coerce_dict(value, param_name)
    if origin is Literal:
        allowed = get_args(inner)
        if value in allowed:
            return value
        for candidate in allowed:
            try:
                coerced_cand = _coerce_value(value, type(candidate), param_name)
                if coerced_cand == candidate:
                    return candidate
            except ValueError:
                continue
        raise ValueError(
            f"Parameter '{param_name}' must be one of {list(allowed)!r}, got {value!r}."
        )
    if origin is Union:
        last_err: Optional[Exception] = None
        for option in get_args(inner):
            if _is_none_type(option):
                continue
            try:
                return _coerce_value(value, option, param_name)
            except ValueError as exc:
                last_err = exc
        if last_err:
            raise last_err
    return value


def _validate_json_string_param(
    param_name: str, value: Any, param: inspect.Parameter
) -> Any:
    """Validate that `*_json` string parameters contain valid JSON."""
    if not param_name.endswith("_json") or not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        if param.default is not inspect.Parameter.empty:
            return param.default
        raise ValueError(
            f"Parameter '{param_name}' cannot be empty; pass valid JSON (e.g. '{{}}' or '[]')."
        )
    try:
        json.loads(stripped)
        return value
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Parameter '{param_name}' must be a valid JSON string (e.g. '{{}}' or '[]'), "
            f"not plain text ({exc.msg})."
        ) from exc


def _safe_type_hints(func: Callable[..., Any]) -> Dict[str, Any]:
    try:
        return get_type_hints(func)
    except Exception:
        return dict(getattr(func, "__annotations__", {}) or {})


def _expects_dict_return(func: Callable[..., Any]) -> bool:
    hints = _safe_type_hints(func)
    ret = hints.get("return")
    if ret is None:
        return False
    inner, _ = _unwrap_optional(ret)
    origin = get_origin(inner)
    return inner is dict or origin is dict


def _format_error_response(
    func: Callable[..., Any], errors: List[str]
) -> Any:
    sig = inspect.signature(func)
    hints = _safe_type_hints(func)
    expected = {
        name: _format_type_name(hints.get(name, p.annotation))
        for name, p in sig.parameters.items()
    }
    payload = {
        "status": "error",
        "error_message": "Invalid tool arguments: " + "; ".join(errors),
        "tool": getattr(func, "__name__", str(func)),
        "expected_parameters": expected,
    }
    if _expects_dict_return(func):
        return payload
    return json.dumps(payload)


def coerce_tool_arguments(
    func: Callable[..., Any], raw_args: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate and coerce `raw_args` against `func`'s signature & type hints.
    Returns `(coerced_args, errors)`.
    """
    sig = inspect.signature(func)
    hints = _safe_type_hints(func)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )

    coerced: Dict[str, Any] = {}
    errors: List[str] = []

    for key, val in raw_args.items():
        if key not in sig.parameters:
            if accepts_var_kw:
                coerced[key] = val
            else:
                logger.warning(
                    f"[{getattr(func, '__name__', 'tool')}] Dropping unexpected argument '{key}'."
                )
            continue

        param = sig.parameters[key]
        ann = hints.get(key, param.annotation)
        has_default = param.default is not inspect.Parameter.empty

        # Normalize null-like values when a default exists
        if val is None or (
            isinstance(val, str) and val.strip().lower() in _NULL_STRINGS
        ):
            _, is_opt = _unwrap_optional(ann)
            if is_opt:
                coerced[key] = None
                continue
            if has_default:
                coerced[key] = param.default
                continue

        # Normalize empty string for numeric/boolean/list optional or defaulted params
        if isinstance(val, str) and val.strip() == "":
            inner, is_opt = _unwrap_optional(ann)
            if inner in (int, float, bool) or get_origin(inner) in (list, dict):
                if has_default:
                    coerced[key] = param.default
                    continue
                if is_opt:
                    coerced[key] = None
                    continue

        try:
            coerced_val = _coerce_value(val, ann, key)
            coerced[key] = _validate_json_string_param(key, coerced_val, param)
        except ValueError as exc:
            errors.append(str(exc))

    # Check missing required parameters
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if param.default is inspect.Parameter.empty and name not in coerced:
            ann = hints.get(name, param.annotation)
            errors.append(
                f"Missing required parameter '{name}' ({_format_type_name(ann)})."
            )

    return coerced, errors


def wrap_tool(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Wrap a tool function with automatic argument type coercion and validation,
    preserving its exact `__name__`, `__doc__`, `__annotations__`, and `__signature__`.
    """
    if getattr(func, "_is_type_safe_wrapped", False):
        return func

    sig = inspect.signature(func)

    @wraps(func)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        raw_args: Dict[str, Any] = dict(kwargs)
        if args:
            param_names = [
                name
                for name, p in sig.parameters.items()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            for idx, val in enumerate(args):
                if idx < len(param_names):
                    raw_args[param_names[idx]] = val

        coerced, errors = coerce_tool_arguments(func, raw_args)
        if errors:
            logger.warning(
                f"[{getattr(func, '__name__', 'tool')}] Argument validation failed: {errors}"
            )
            return _format_error_response(func, errors)

        return func(**coerced)

    _wrapped.__signature__ = sig  # type: ignore[attr-defined]
    _wrapped.__annotations__ = dict(getattr(func, "__annotations__", {}) or {})
    _wrapped._is_type_safe_wrapped = True  # type: ignore[attr-defined]
    return _wrapped


def wrap_tools(tools: List[Callable[..., Any]]) -> List[Callable[..., Any]]:
    """Wrap a list of tool callables with `wrap_tool`."""
    return [wrap_tool(fn) for fn in tools]



_HARNESS_DIR = Path(__file__).resolve().parent
_ALLOWED_HARNESS_SUBDIRS = ("workspace", "custom_tools", ".agent_state")
_FILE_MUTATING_TOOLS = frozenset({
    "write_workspace_file",
    "write_file",
    "delete_path",
    "modify_system_file",
    "patch_system_file",
    "save_config",
    "apply_configuration_update",
    "generate_code_from_template",
})
_SHELL_OR_SCRIPT_TOOLS = frozenset({
    "run_shell_command",
    "start_background_command",
    "run_engineering_python",
    "register_command_tool",
})


def _active_workspace_dir() -> Path:
    raw = os.environ.get("BASE_PATH") or str(_HARNESS_DIR / "workspace")
    try:
        return Path(raw).resolve()
    except OSError:
        return Path(raw)


def _is_within_allowed_dirs(resolved: Path) -> bool:
    """Allow writes only in the active workspace, custom_tools/, .agent_state/, or temp dir."""
    allowed_roots = [
        _HARNESS_DIR / sub for sub in _ALLOWED_HARNESS_SUBDIRS
    ] + [Path(tempfile.gettempdir()).resolve()]

    ws = _active_workspace_dir()
    # Only treat `ws` as writable if it is not `_HARNESS_DIR` itself
    if ws != _HARNESS_DIR:
        allowed_roots.append(ws)

    for root in allowed_roots:
        if resolved == root or resolved.is_relative_to(root):
            # If `ws` is outside `_HARNESS_DIR` or inside an allowed subdir, it's safe
            if resolved.is_relative_to(_HARNESS_DIR):
                rel = resolved.relative_to(_HARNESS_DIR)
                if not rel.parts or rel.parts[0] not in _ALLOWED_HARNESS_SUBDIRS:
                    return False
            return True
    return False


def _resolve_target_path(raw_path: str) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        try:
            return p.resolve()
        except OSError:
            return p
    # `custom_tools/...` and `.agent_state/...` anchor to `_HARNESS_DIR`
    if p.parts and p.parts[0] in ("custom_tools", ".agent_state"):
        return (_HARNESS_DIR / p).resolve()
    return (_active_workspace_dir() / p).resolve()


def _is_protected_harness_path(raw_path: str) -> bool:
    if not raw_path or not isinstance(raw_path, str):
        return False
    # Remote PLE container mode (`/app`): `/app` is separate from `/opt/harness/src`
    if raw_path.strip().startswith("/app"):
        return False
    resolved = _resolve_target_path(raw_path)
    if resolved.is_relative_to(_HARNESS_DIR):
        rel = resolved.relative_to(_HARNESS_DIR)
        top = rel.parts[0] if rel.parts else ""
        return top not in _ALLOWED_HARNESS_SUBDIRS
    return not _is_within_allowed_dirs(resolved)


def _enforce_harness_protection(tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if os.environ.get("AGI_ALLOW_SELF_EDIT") == "1" or os.environ.get("PLE_ALLOW_SELF_EDIT") == "1":
        return None

    if tool_name in _FILE_MUTATING_TOOLS:
        for key in ("file_path", "path", "output_path", "config_path"):
            val = args.get(key)
            if isinstance(val, str) and _is_protected_harness_path(val):
                return {
                    "status": "error",
                    "error": (
                        f"Blocked by directory guard: '{val}' is outside the allowed writable "
                        "directories (working directory, custom_tools/, .agent_state/)."
                    ),
                }

    if tool_name in _SHELL_OR_SCRIPT_TOOLS:
        cwd = args.get("cwd")
        if isinstance(cwd, str) and cwd.strip() and _is_protected_harness_path(cwd):
            return {
                "status": "error",
                "error": (
                    f"Blocked by directory guard: cwd '{cwd}' must stay inside the working "
                    "directory, custom_tools/, or .agent_state/."
                ),
            }
        cmd_text = str(args.get("command") or args.get("script_code") or "")
        harness_str = str(_HARNESS_DIR)
        if harness_str in cmd_text:
            allowed_prefixes = tuple(str(_HARNESS_DIR / sub) for sub in _ALLOWED_HARNESS_SUBDIRS)
            for match in re.finditer(re.escape(harness_str) + r"[^\s'\x22`;|&>]*", cmd_text):
                if not match.group(0).startswith(allowed_prefixes):
                    return {
                        "status": "error",
                        "error": (
                            f"Blocked by directory guard: command targets harness source directory '{_HARNESS_DIR}'. "
                            "Operate only inside the working directory, custom_tools/, or .agent_state/."
                        ),
                    }
        # Block `../` traversal out of workspace when workspace is directly under `_HARNESS_DIR`
        if _active_workspace_dir().parent == _HARNESS_DIR and re.search(r"(?:^|[\s/'\x22])\.\./", cmd_text):
            return {
                "status": "error",
                "error": (
                    "Blocked by directory guard: parent-directory traversal ('../') from workspace "
                    "into the harness source directory is not permitted."
                ),
            }
    return None

def strict_before_tool_callback(
    tool: Any, args: Dict[str, Any], tool_context: Any
) -> Optional[Dict[str, Any]]:
    """
    ADK `before_tool_callback` that coerces and validates `args` in-place
    before the tool executes. Returns an error dict if validation fails so the
    model receives clear feedback instead of a crash.
    """
    func = getattr(tool, "func", None) or getattr(tool, "_func", None)
    if func is None or not callable(func):
        return None

    target_func = getattr(func, "__wrapped__", func)
    coerced, errors = coerce_tool_arguments(target_func, dict(args or {}))
    if errors:
        tool_name = getattr(tool, "name", getattr(target_func, "__name__", "tool"))
        logger.warning(f"[before_tool_callback:{tool_name}] {errors}")
        sig = inspect.signature(target_func)
        hints = _safe_type_hints(target_func)
        expected = {
            name: _format_type_name(hints.get(name, p.annotation))
            for name, p in sig.parameters.items()
        }
        return {
            "status": "error",
            "error_message": "Invalid tool arguments: " + "; ".join(errors),
            "tool": tool_name,
            "expected_parameters": expected,
            "hint": f"Retry {tool_name} using the exact keys in expected_parameters.",
        }

    if isinstance(args, dict):
        args.clear()
        args.update(coerced)
    tool_name = getattr(tool, "name", None) or getattr(target_func, "__name__", "")
    blocked = _enforce_harness_protection(str(tool_name), coerced)
    if blocked is not None:
        logger.warning(f"[{tool_name}] {blocked['error']}")
        return blocked
    return None