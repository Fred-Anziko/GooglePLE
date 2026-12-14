"""
Physical-Engineering Solver Tools for `solverAgent`.

Provides unit-safe engineering calculations, PDF/drawing/spec inspection,
spreadsheet analysis, CAD (DXF) and BIM (IFC4) geometry/clash checks, and
deliverable self-verification within the active workspace.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import sys
import uuid
from typing import Annotated, Any, Dict, List
from pydantic import Field

import contextlib
import os
import developer_tools as dev_tools
import taskbridge_adapter

logger = logging.getLogger("solverAgent.tools")


def _ok(message: str, **kwargs: Any) -> str:
    payload = {"status": "success", "message": message}
    payload.update(kwargs)
    return json.dumps(payload, default=str)


def _err(message: str, **kwargs: Any) -> str:
    payload = {"status": "error", "error_message": message}
    payload.update(kwargs)
    return json.dumps(payload, default=str)



@contextlib.contextmanager
def _resolve_readable_path(file_path: str):
    """Yield a local Path for `file_path`, fetching from `taskbridge` when remote."""
    session, _ = taskbridge_adapter.get_active_session()
    if session is None:
        yield Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
        return
    remote_target = file_path if os.path.isabs(file_path) else os.path.join(dev_tools.base_path_str or "/app", file_path)
    data = taskbridge_adapter.bridge_read_file(remote_target)
    suffix = Path(remote_target).suffix or ".bin"
    tmp_path = Path(tempfile.gettempdir()) / f"ple_inspect_{uuid.uuid4().hex[:8]}{suffix}"
    tmp_path.write_bytes(data)
    try:
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def _fetch_for_inspection(file_path: str):
    """Return `(local_path, temp_path_to_cleanup)` for local or remote task files."""
    if taskbridge_adapter.get_active_session()[0] is None:
        return Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path)), None
    remote_target = file_path if os.path.isabs(file_path) else os.path.join(dev_tools.base_path_str or "/app", file_path)
    data = taskbridge_adapter.bridge_read_file(remote_target)
    suffix = Path(remote_target).suffix or ".bin"
    tmp_path = Path(tempfile.gettempdir()) / f"ple_inspect_{uuid.uuid4().hex[:8]}{suffix}"
    tmp_path.write_bytes(data)
    return tmp_path, tmp_path

def convert_units(
    value: float,
    from_unit: Annotated[str, Field(min_length=1, description="Source physical unit (e.g. 'psi', 'kN', 'ft').")],
    to_unit: Annotated[str, Field(min_length=1, description="Target physical unit (e.g. 'MPa', 'lbf', 'm').")],
) -> str:
    """
    Convert a physical quantity between units using `pint` dimensional analysis
    (e.g., `value=100`, `from_unit="psi"`, `to_unit="MPa"`).
    """
    try:
        import pint  # type: ignore
    except ImportError:
        return _err(
            "The `pint` package is not installed. Install it via `pip install pint` "
            "or use `run_engineering_python`."
        )

    try:
        ureg = pint.UnitRegistry()
        qty = float(value) * ureg(from_unit)
        converted = qty.to(to_unit)
        return _ok(
            f"Converted {value} {from_unit} to {to_unit}.",
            input_value=float(value),
            from_unit=from_unit,
            to_unit=to_unit,
            result=float(converted.magnitude),
            formatted=f"{converted.magnitude:.6g} {converted.units:~}",
        )
    except Exception as exc:
        return _err(f"Unit conversion failed ({from_unit} -> {to_unit}): {exc}")


def run_engineering_python(
    script_code: Annotated[str, Field(min_length=1, description="Self-contained Python calculation script.")],
    timeout: Annotated[int, Field(ge=5, le=600)] = 120,
    env_name: str = ".venv",
) -> str:
    """
    Execute a self-contained Python engineering calculation script (using `numpy`,
    `scipy`, `sympy`, `pint`, etc.) inside the active workspace and return stdout/stderr.
    """
    if not script_code.strip():
        return _err("`script_code` cannot be empty.")

    if taskbridge_adapter.get_active_session()[0] is not None:
        marker = f"EOF_PLE_SOLVER_{uuid.uuid4().hex[:8]}"
        cmd = f"python3 - << '{marker}'\n{script_code}\n{marker}"
        try:
            res = taskbridge_adapter.bridge_exec(cmd, timeout_sec=max(5, int(timeout)))
            rc = int(res.get("exit_code", 1))
            stdout, trunc_out = dev_tools._clip_head_tail(str(res.get("output") or ""))
            return json.dumps({
                "status": "success" if rc == 0 else "error",
                "return_code": rc,
                "stdout": stdout,
                "stderr": "",
                "truncated": trunc_out,
            })
        except Exception as exc:
            return _err(f"Failed to execute remote engineering script: {exc}")

    base = Path(dev_tools.base_path_str).resolve()
    state_dir = base / ".agent_state" / "solver_scripts"
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        state_dir = Path(tempfile.gettempdir()) / ".agent_state" / "solver_scripts"
        state_dir.mkdir(parents=True, exist_ok=True)

    script_path = state_dir / f"solve_{uuid.uuid4().hex[:8]}.py"
    script_path.write_text(script_code, encoding="utf-8")

    python_exe = dev_tools._get_venv_python(env_name)
    try:
        proc = subprocess.run(
            [python_exe, str(script_path)],
            cwd=str(base),
            capture_output=True,
            text=True,
            timeout=max(5, int(timeout)),
        )
        stdout, trunc_out = dev_tools._clip_head_tail(proc.stdout)
        stderr, trunc_err = dev_tools._clip_head_tail(proc.stderr)
        return json.dumps({
            "status": "success" if proc.returncode == 0 else "error",
            "return_code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": trunc_out or trunc_err,
        })
    except subprocess.TimeoutExpired:
        return _err(f"Engineering script timed out after {timeout}s.")
    except Exception as exc:
        return _err(f"Failed to execute engineering script: {exc}")
    finally:
        script_path.unlink(missing_ok=True)


def inspect_pdf_drawing(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to the PDF inside the workspace.")],
    start_page: Annotated[int, Field(ge=1)] = 1,
    max_pages: Annotated[int, Field(ge=1, le=25)] = 10,
    search_query: str = "",
) -> str:
    """
    Extract text and tables from an engineering PDF (drawings, spec packages,
    geotechnical reports) using `pdfplumber` or `pypdf`.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"PDF file not found: {file_path}")

    start_idx = max(0, int(start_page) - 1)
    cap = max(1, min(int(max_pages), 25))
    needle = search_query.strip().lower()

    try:
        import pdfplumber  # type: ignore

        pages_out: List[Dict[str, Any]] = []
        with pdfplumber.open(str(abs_path)) as pdf:
            total_pages = len(pdf.pages)
            for idx in range(start_idx, min(total_pages, start_idx + cap)):
                page = pdf.pages[idx]
                text = (page.extract_text() or "").strip()
                if needle and needle not in text.lower():
                    continue
                tables = page.extract_tables() or []
                pages_out.append({
                    "page": idx + 1,
                    "text": text[:4000],
                    "table_count": len(tables),
                    "tables_preview": tables[:3],
                })
        return _ok(
            f"Inspected PDF '{file_path}'.",
            file_path=str(abs_path),
            total_pages=total_pages,
            returned_pages=len(pages_out),
            pages=pages_out,
        )
    except ImportError:
        pass
    except Exception as exc:
        return _err(f"pdfplumber failed on '{file_path}': {exc}")

    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(abs_path))
        total_pages = len(reader.pages)
        pages_out = []
        for idx in range(start_idx, min(total_pages, start_idx + cap)):
            text = (reader.pages[idx].extract_text() or "").strip()
            if needle and needle not in text.lower():
                continue
            pages_out.append({"page": idx + 1, "text": text[:4000]})
        return _ok(
            f"Inspected PDF '{file_path}' via pypdf.",
            file_path=str(abs_path),
            total_pages=total_pages,
            returned_pages=len(pages_out),
            pages=pages_out,
        )
    except ImportError:
        return _err("Install `pdfplumber` or `pypdf` to inspect PDF drawings.")
    except Exception as exc:
        return _err(f"Failed to read PDF '{file_path}': {exc}")


def inspect_spreadsheet(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to .xlsx/.xlsm/.csv inside the workspace.")],
    sheet_name: str = "",
    max_rows: Annotated[int, Field(ge=1, le=200)] = 80,
) -> str:
    """
    Read an engineering spreadsheet (`.xlsx`, `.xlsm`, or `.csv`) and return
    sheet names, dimensions, and row previews.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"Spreadsheet not found: {file_path}")

    cap = max(1, min(int(max_rows), 200))
    suffix = abs_path.suffix.lower()

    if suffix == ".csv":
        try:
            with abs_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.reader(fh)
                rows = [row for _, row in zip(range(cap), reader)]
            return _ok(
                f"Read CSV '{file_path}'.",
                file_path=str(abs_path),
                row_count_preview=len(rows),
                rows=rows,
            )
        except Exception as exc:
            return _err(f"Failed to read CSV '{file_path}': {exc}")

    try:
        import openpyxl  # type: ignore

        wb = openpyxl.load_workbook(str(abs_path), data_only=True, read_only=True)
        sheet_names = list(wb.sheetnames)
        target_sheet = sheet_name.strip() or sheet_names[0]
        if target_sheet not in sheet_names:
            wb.close()
            return _err(
                f"Sheet '{target_sheet}' not found. Available: {sheet_names}"
            )
        ws = wb[target_sheet]
        rows: List[List[Any]] = []
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx >= cap:
                break
            rows.append(list(row))
        wb.close()
        return _ok(
            f"Read workbook '{file_path}' (sheet '{target_sheet}').",
            file_path=str(abs_path),
            sheets=sheet_names,
            active_sheet=target_sheet,
            row_count_preview=len(rows),
            rows=rows,
        )
    except ImportError:
        return _err("Install `openpyxl` to inspect Excel workbooks.")
    except Exception as exc:
        return _err(f"Failed to read workbook '{file_path}': {exc}")


def inspect_dxf_geometry(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to .dxf file inside the workspace.")],
    layer_filter: str = "",
) -> str:
    """
    Inspect a CAD `.dxf` file using `ezdxf`, summarizing layers, entity types,
    and text callouts.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"DXF file not found: {file_path}")

    try:
        import ezdxf  # type: ignore

        doc = ezdxf.readfile(str(abs_path))
        msp = doc.modelspace()
        layers = [layer.dxf.name for layer in doc.layers]
        entity_counts: Dict[str, int] = {}
        callouts: List[Dict[str, str]] = []
        filt = layer_filter.strip().lower()

        for ent in msp:
            layer = str(getattr(ent.dxf, "layer", ""))
            if filt and filt not in layer.lower():
                continue
            etype = ent.dxftype()
            entity_counts[etype] = entity_counts.get(etype, 0) + 1
            if etype in ("TEXT", "MTEXT") and len(callouts) < 80:
                txt = ent.plain_text() if etype == "MTEXT" else str(getattr(ent.dxf, "text", ""))
                if txt.strip():
                    callouts.append({"layer": layer, "text": txt.strip()[:200]})

        return _ok(
            f"Inspected DXF '{file_path}'.",
            file_path=str(abs_path),
            dxf_version=doc.dxfversion,
            layers=layers[:100],
            entity_counts=entity_counts,
            text_callouts=callouts,
        )
    except ImportError:
        return _err("Install `ezdxf` to inspect DXF CAD files.")
    except Exception as exc:
        return _err(f"Failed to inspect DXF '{file_path}': {exc}")


def check_ifc_model(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to .ifc file inside the workspace.")],
    check_clashes: bool = True,
    max_clashes: Annotated[int, Field(ge=1, le=200)] = 50,
) -> str:
    """
    Validate an IFC4/IFC2x3 BIM model using `ifcopenshell`, reporting element counts
    and optional structural-vs-MEP bounding-box clash checks.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"IFC file not found: {file_path}")

    try:
        import ifcopenshell  # type: ignore

        model = ifcopenshell.open(str(abs_path))
        classes = [
            "IfcBuildingStorey",
            "IfcWall",
            "IfcSlab",
            "IfcBeam",
            "IfcColumn",
            "IfcPipeSegment",
            "IfcDuctSegment",
            "IfcFlowTerminal",
            "IfcSpace",
        ]
        counts = {cls: len(model.by_type(cls)) for cls in classes}
        clashes: List[Dict[str, Any]] = []

        if check_clashes:
            try:
                import ifcopenshell.geom  # type: ignore

                settings = ifcopenshell.geom.settings()

                def _bbox(elem: Any):
                    shape = ifcopenshell.geom.create_shape(settings, elem)
                    verts = shape.geometry.verts
                    if not verts:
                        return None
                    xs, ys, zs = verts[0::3], verts[1::3], verts[2::3]
                    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))

                def _overlaps(a: tuple, b: tuple) -> bool:
                    return (
                        a[0] < b[3] and a[3] > b[0]
                        and a[1] < b[4] and a[4] > b[1]
                        and a[2] < b[5] and a[5] > b[2]
                    )

                struct_elems = model.by_type("IfcBeam") + model.by_type("IfcColumn")
                mep_elems = model.by_type("IfcPipeSegment") + model.by_type("IfcDuctSegment")

                struct_boxes = [(e, _bbox(e)) for e in struct_elems[:200]]
                mep_boxes = [(e, _bbox(e)) for e in mep_elems[:200]]

                for s_el, s_box in struct_boxes:
                    if s_box is None:
                        continue
                    for m_el, m_box in mep_boxes:
                        if m_box is None:
                            continue
                        if _overlaps(s_box, m_box):
                            clashes.append({
                                "structural": f"{s_el.is_a()}:{s_el.GlobalId}",
                                "mep": f"{m_el.is_a()}:{m_el.GlobalId}",
                            })
                            if len(clashes) >= max_clashes:
                                break
                    if len(clashes) >= max_clashes:
                        break
            except Exception as geom_exc:
                return _ok(
                    f"IFC parsed (schema {model.schema}), but geometry clash check failed: {geom_exc}",
                    schema=model.schema,
                    element_counts=counts,
                )

        return _ok(
            f"IFC model '{file_path}' checked (schema {model.schema}).",
            schema=model.schema,
            element_counts=counts,
            clash_count=len(clashes),
            clashes=clashes,
        )
    except ImportError:
        return _err("Install `ifcopenshell` to inspect and clash-check IFC models.")
    except Exception as exc:
        return _err(f"Failed to inspect IFC model '{file_path}': {exc}")


def verify_engineering_deliverable(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to deliverable inside the workspace.")],
    min_size_bytes: Annotated[int, Field(ge=1)] = 10,
) -> str:
    """
    Verify that a generated engineering deliverable exists, meets minimum size,
    contains no leftover placeholder tokens (`TBD`, `TODO`, `[Insert`), and
    parses cleanly for structured formats.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"Deliverable not found: {file_path}")

    size = abs_path.stat().st_size
    if size < int(min_size_bytes):
        return _err(f"Deliverable '{file_path}' is too small ({size} bytes).")

    suffix = abs_path.suffix.lower()
    issues: List[str] = []

    if suffix in (".md", ".txt", ".json", ".csv", ".yaml", ".yml"):
        text = abs_path.read_text(encoding="utf-8", errors="replace")
        for pat in (r"\bTBD\b", r"\bTODO\b", r"\[Insert\b", r"\bXX%\b"):
            if re.search(pat, text, flags=re.IGNORECASE):
                issues.append(f"Found placeholder pattern '{pat}'.")
        if suffix == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                issues.append(f"Invalid JSON: {exc}")
    elif suffix == ".py":
        import py_compile
        try:
            py_compile.compile(str(abs_path), doraise=True)
        except py_compile.PyCompileError as exc:
            issues.append(f"Python syntax error: {exc}")
    elif suffix in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # type: ignore
            wb = openpyxl.load_workbook(str(abs_path), read_only=True)
            if not wb.sheetnames:
                issues.append("Workbook has no sheets.")
            wb.close()
        except ImportError:
            pass
        except Exception as exc:
            issues.append(f"Invalid Excel workbook: {exc}")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
            reader = PdfReader(str(abs_path))
            if len(reader.pages) == 0:
                issues.append("PDF has 0 pages.")
        except ImportError:
            pass
        except Exception as exc:
            issues.append(f"Invalid PDF: {exc}")

    if issues:
        return _err(
            f"Deliverable '{file_path}' failed verification.",
            file_path=str(abs_path),
            size_bytes=size,
            issues=issues,
        )

    return _ok(
        f"Deliverable '{file_path}' passed verification.",
        file_path=str(abs_path),
        size_bytes=size,
    )
