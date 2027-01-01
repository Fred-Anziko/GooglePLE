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


def _extract_pypdf_annotations(page_obj: Any) -> List[Dict[str, Any]]:
    """Extract PDF annotations/markups (comments, callouts, stamps) from a pypdf page."""
    annots_out: List[Dict[str, Any]] = []
    try:
        raw_annots = page_obj.get("/Annots") or []
        for ref in raw_annots[:50]:
            obj = ref.get_object() if hasattr(ref, "get_object") else ref
            if not isinstance(obj, dict):
                continue
            subtype = str(obj.get("/Subtype", "")).lstrip("/")
            contents = str(obj.get("/Contents", "") or "").strip()
            author = str(obj.get("/T", "") or "").strip()
            subject = str(obj.get("/Subj", "") or "").strip()
            rect = obj.get("/Rect")
            if contents or subject or subtype not in ("", "Link"):
                annots_out.append({
                    "subtype": subtype,
                    "author": author,
                    "subject": subject,
                    "contents": contents[:1000],
                    "rect": [round(float(x), 2) for x in rect] if rect else None,
                })
    except Exception:
        pass
    return annots_out


def inspect_pdf_drawing(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to the PDF inside the workspace.")],
    start_page: Annotated[int, Field(ge=1)] = 1,
    max_pages: Annotated[int, Field(ge=1, le=25)] = 10,
    search_query: str = "",
) -> str:
    """
    Extract text, tables, annotations/EOR markups, and vector geometry counts
    from an engineering PDF (drawings, spec packages, geotechnical reports).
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

    # Optional pypdf reader for annotations + AcroForm fields alongside pdfplumber
    pypdf_reader = None
    form_fields: Dict[str, Any] = {}
    try:
        from pypdf import PdfReader  # type: ignore

        pypdf_reader = PdfReader(str(abs_path))
        raw_fields = pypdf_reader.get_fields() or {}
        for k, v in list(raw_fields.items())[:40]:
            if isinstance(v, dict) and v.get("/V") is not None:
                form_fields[str(k)] = str(v.get("/V"))[:200]
    except Exception:
        pypdf_reader = None

    try:
        import pdfplumber  # type: ignore

        pages_out: List[Dict[str, Any]] = []
        with pdfplumber.open(str(abs_path)) as pdf:
            total_pages = len(pdf.pages)
            for idx in range(start_idx, min(total_pages, start_idx + cap)):
                page = pdf.pages[idx]
                text = (page.extract_text() or "").strip()
                annots = (
                    _extract_pypdf_annotations(pypdf_reader.pages[idx])
                    if pypdf_reader is not None and idx < len(pypdf_reader.pages)
                    else []
                )
                if not annots and getattr(page, "annots", None):
                    for a in (page.annots or [])[:50]:
                        data = a.get("data", {}) if isinstance(a, dict) else {}
                        contents = str(a.get("contents") or data.get("Contents") or "").strip()
                        if contents or a.get("title"):
                            annots.append({
                                "subtype": str(data.get("Subtype", "")).lstrip("/"),
                                "author": str(a.get("title") or data.get("T") or ""),
                                "contents": contents[:1000],
                            })

                annot_blob = " ".join(
                    f"{a.get('author', '')} {a.get('subject', '')} {a.get('contents', '')}"
                    for a in annots
                ).lower()
                if needle and needle not in text.lower() and needle not in annot_blob:
                    continue

                tables = page.extract_tables() or []
                vector_summary = {
                    "width_pt": round(float(getattr(page, "width", 0) or 0), 1),
                    "height_pt": round(float(getattr(page, "height", 0) or 0), 1),
                    "lines": len(getattr(page, "lines", None) or []),
                    "rects": len(getattr(page, "rects", None) or []),
                    "curves": len(getattr(page, "curves", None) or []),
                    "images": len(getattr(page, "images", None) or []),
                }
                pages_out.append({
                    "page": idx + 1,
                    "text": text[:4000],
                    "table_count": len(tables),
                    "tables_preview": tables[:3],
                    "annotations": annots[:25],
                    "vector_geometry": vector_summary,
                })
        return _ok(
            f"Inspected PDF '{file_path}'.",
            file_path=str(abs_path),
            total_pages=total_pages,
            returned_pages=len(pages_out),
            form_fields=form_fields,
            pages=pages_out,
        )
    except ImportError:
        pass
    except Exception as exc:
        return _err(f"pdfplumber failed on '{file_path}': {exc}")

    if pypdf_reader is not None:
        total_pages = len(pypdf_reader.pages)
        pages_out = []
        for idx in range(start_idx, min(total_pages, start_idx + cap)):
            page_obj = pypdf_reader.pages[idx]
            text = (page_obj.extract_text() or "").strip()
            annots = _extract_pypdf_annotations(page_obj)
            annot_blob = " ".join(
                f"{a.get('author', '')} {a.get('subject', '')} {a.get('contents', '')}"
                for a in annots
            ).lower()
            if needle and needle not in text.lower() and needle not in annot_blob:
                continue
            pages_out.append({
                "page": idx + 1,
                "text": text[:4000],
                "annotations": annots[:25],
            })
        return _ok(
            f"Inspected PDF '{file_path}' via pypdf.",
            file_path=str(abs_path),
            total_pages=total_pages,
            returned_pages=len(pages_out),
            form_fields=form_fields,
            pages=pages_out,
        )
    return _err("Install `pdfplumber` or `pypdf` to inspect PDF drawings.")


def inspect_docx_document(
    file_path: Annotated[str, Field(min_length=1, description="Relative path to the .docx file inside the workspace.")],
    max_paragraphs: Annotated[int, Field(ge=1, le=500)] = 150,
    max_tables: Annotated[int, Field(ge=1, le=50)] = 20,
    search_query: str = "",
) -> str:
    """
    Extract headings, paragraphs, tables, and review comments from a `.docx`
    engineering specification, memo, or bid-package document.
    Uses `python-docx` when available, with a built-in XML fallback.
    """
    try:
        abs_path = Path(dev_tools.get_absolute_path(dev_tools.base_path_str, file_path))
    except ValueError as exc:
        return _err(str(exc))

    if not abs_path.is_file():
        return _err(f"DOCX file not found: {file_path}")

    needle = search_query.strip().lower()
    paragraphs_out: List[Dict[str, str]] = []
    tables_out: List[List[List[str]]] = []
    comments_out: List[Dict[str, str]] = []

    # Extract review comments directly from word/comments.xml (works regardless of python-docx)
    try:
        import zipfile
        import xml.etree.ElementTree as ET

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(str(abs_path), "r") as zf:
            if "word/comments.xml" in zf.namelist():
                root = ET.fromstring(zf.read("word/comments.xml"))
                for c in root.findall(f".//{w_ns}comment")[:50]:
                    txt = "".join(t.text or "" for t in c.findall(f".//{w_ns}t")).strip()
                    if txt and (not needle or needle in txt.lower()):
                        comments_out.append({
                            "id": str(c.attrib.get(f"{w_ns}id", "")),
                            "author": str(c.attrib.get(f"{w_ns}author", "")),
                            "date": str(c.attrib.get(f"{w_ns}date", "")),
                            "text": txt[:1000],
                        })
    except Exception:
        pass

    try:
        from docx import Document  # type: ignore

        doc = Document(str(abs_path))
        for p in doc.paragraphs:
            txt = (p.text or "").strip()
            if not txt:
                continue
            if needle and needle not in txt.lower():
                continue
            style_name = str(getattr(p.style, "name", "") or "Normal")
            paragraphs_out.append({"style": style_name, "text": txt[:1500]})
            if len(paragraphs_out) >= max_paragraphs:
                break

        for tbl in doc.tables[:max_tables]:
            rows_data: List[List[str]] = []
            for row in tbl.rows[:100]:
                cells = [c.text.strip().replace("\n", " ")[:300] for c in row.cells]
                if needle and not any(needle in cell.lower() for cell in cells):
                    continue
                rows_data.append(cells)
            if rows_data:
                tables_out.append(rows_data)

        return _ok(
            f"Inspected DOCX '{file_path}'.",
            file_path=str(abs_path),
            paragraph_count=len(paragraphs_out),
            table_count=len(tables_out),
            comment_count=len(comments_out),
            paragraphs=paragraphs_out,
            tables=tables_out,
            comments=comments_out,
        )
    except ImportError:
        pass
    except Exception as exc:
        return _err(f"python-docx failed on '{file_path}': {exc}")

    # Built-in XML fallback if python-docx is not installed
    try:
        import zipfile
        import xml.etree.ElementTree as ET

        w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        with zipfile.ZipFile(str(abs_path), "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return _err(f"Invalid DOCX archive (missing word/document.xml): {file_path}")
            root = ET.fromstring(zf.read("word/document.xml"))
            for p in root.findall(f".//{w_ns}p"):
                txt = "".join(t.text or "" for t in p.findall(f".//{w_ns}t")).strip()
                if not txt:
                    continue
                if needle and needle not in txt.lower():
                    continue
                p_style = p.find(f".//{w_ns}pStyle")
                style_name = str(p_style.attrib.get(f"{w_ns}val", "Normal")) if p_style is not None else "Normal"
                paragraphs_out.append({"style": style_name, "text": txt[:1500]})
                if len(paragraphs_out) >= max_paragraphs:
                    break
            for tbl in root.findall(f".//{w_ns}tbl")[:max_tables]:
                rows_data = []
                for tr in tbl.findall(f".//{w_ns}tr")[:100]:
                    row_cells = []
                    for tc in tr.findall(f".//{w_ns}tc"):
                        cell_txt = " ".join(
                            "".join(t.text or "" for t in cp.findall(f".//{w_ns}t")).strip()
                            for cp in tc.findall(f".//{w_ns}p")
                        ).strip()[:300]
                        row_cells.append(cell_txt)
                    if needle and not any(needle in cell.lower() for cell in row_cells):
                        continue
                    rows_data.append(row_cells)
                if rows_data:
                    tables_out.append(rows_data)

        return _ok(
            f"Inspected DOCX '{file_path}' via XML fallback.",
            file_path=str(abs_path),
            paragraph_count=len(paragraphs_out),
            table_count=len(tables_out),
            comment_count=len(comments_out),
            paragraphs=paragraphs_out,
            tables=tables_out,
            comments=comments_out,
        )
    except Exception as exc:
        return _err(f"Failed to read DOCX '{file_path}': {exc}")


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


def index_project_manifest(
    max_files: Annotated[int, Field(ge=1, le=500)] = 200,
    output_path: Annotated[str, Field(description="Optional manifest output path; defaults to workspace/.agent_state or /tmp/googleple_state.")] = "",
) -> str:
    """
    Zero-token upfront scan of workspace files producing a compact `project_manifest.json`
    mapping filenames, categories (cad/bim/spreadsheet/pdf/document/email/code), sizes,
    modified times, and possible revision/addendum flags so long-horizon tasks never miss
    late-stage updates or re-read large files unnecessarily.
    """
    import tempfile
    from datetime import datetime, timezone

    ws = Path(dev_tools.base_path_str).resolve()
    skip_dirs = {".git", "__pycache__", "node_modules", ".venv", "venv", ".agent_state", ".pytest_cache"}
    cat_map = {
        ".dxf": "cad", ".dwg": "cad", ".step": "cad", ".stp": "cad", ".iges": "cad", ".stl": "cad",
        ".ifc": "bim", ".rvt": "bim", ".nwd": "bim",
        ".xlsx": "spreadsheet", ".xls": "spreadsheet", ".csv": "spreadsheet", ".tsv": "spreadsheet",
        ".pdf": "pdf",
        ".docx": "document", ".doc": "document", ".md": "document", ".txt": "document",
        ".eml": "email", ".msg": "email", ".mbox": "email",
        ".py": "code", ".sh": "code", ".json": "data", ".yaml": "data", ".yml": "data",
    }
    rev_pat = re.compile(r"(rev[ _-]?\d+|addendum|amendment|errata|final|updated|corrigend|v[2-9]|_r\d+)", re.IGNORECASE)

    files_out: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    revisions: List[str] = []

    if ws.is_dir():
        all_paths = []
        for fp in ws.rglob("*"):
            if any(part in skip_dirs for part in fp.relative_to(ws).parts):
                continue
            if fp.is_file() and not fp.name.startswith("."):
                all_paths.append(fp)
        all_paths.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)

        for fp in all_paths[: int(max_files)]:
            try:
                st_info = fp.stat()
                rel = str(fp.relative_to(ws))
                ext = fp.suffix.lower()
                cat = cat_map.get(ext, "other")
                counts[cat] = counts.get(cat, 0) + 1
                is_rev = bool(rev_pat.search(rel))
                if is_rev:
                    revisions.append(rel)
                files_out.append({
                    "path": rel,
                    "category": cat,
                    "ext": ext,
                    "size_bytes": int(st_info.st_size),
                    "modified_utc": datetime.fromtimestamp(st_info.st_mtime, tz=timezone.utc).isoformat(),
                    "possible_revision": is_rev,
                })
            except OSError:
                continue

    manifest = {
        "workspace": str(ws),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_indexed": len(files_out),
        "category_counts": counts,
        "possible_revisions": revisions[:40],
        "files": files_out,
    }

    target_candidates = []
    if output_path:
        target_candidates.append(Path(output_path))
    target_candidates.extend([
        ws / ".agent_state" / "project_manifest.json",
        Path(tempfile.gettempdir()) / "googleple_state" / "project_manifest.json",
    ])

    written_to = ""
    for cand in target_candidates:
        try:
            cand.parent.mkdir(parents=True, exist_ok=True)
            cand.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            written_to = str(cand)
            break
        except OSError:
            continue

    return _ok(
        f"Indexed {len(files_out)} workspace file(s) into {written_to or 'memory'}.",
        manifest_path=written_to,
        total_indexed=len(files_out),
        category_counts=counts,
        possible_revisions=revisions[:20],
    )


def inspect_image_sheet(
    file_path: str,
    question: str = "",
) -> str:
    """
    Visually read an engineering drawing sheet or image (PNG, JPEG, WEBP, GIF)
    using the active multimodal LLM endpoint via `image_url` data URI.
    Use this for raster drawing sets (e.g. `A-101.png`, `A-301.png`, `M-101.png`)
    instead of counting pixels with `numpy`/`zlib`/`PIL`.
    """
    import base64
    import urllib.error
    import urllib.request

    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    ext = Path(str(file_path or "")).suffix.lower()
    mime = mime_map.get(ext, "image/png")
    if ext and ext not in mime_map:
        return _err(
            f"Unsupported image extension '{ext}' for inspect_image_sheet. "
            f"Supported: {sorted(mime_map.keys())}"
        )

    try:
        with _resolve_readable_path(file_path) as local_path:
            if not local_path.is_file():
                return _err(f"Image file not found: {file_path}")
            raw_bytes = local_path.read_bytes()
    except Exception as exc:
        return _err(f"Could not read image '{file_path}': {exc}")

    if not raw_bytes:
        return _err(f"Image file is empty: {file_path}")
    if len(raw_bytes) > 15 * 1024 * 1024:
        return _err(f"Image too large ({len(raw_bytes)} bytes > 15 MiB limit): {file_path}")

    b64 = base64.b64encode(raw_bytes).decode("ascii")
    api_base = (
        os.environ.get("GEM_DEV_ADK_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("MODEL_BASE_URL")
        or os.environ.get("GOOGLE_GEMINI_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "http://127.0.0.1:8080/v1"
    ).rstrip("/")
    endpoint = api_base if api_base.endswith("/chat/completions") else f"{api_base}/chat/completions"
    api_key = (
        os.environ.get("GEM_DEV_ADK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("MODEL_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("ANTHROPIC_API_KEY")
        or "local"
    )
    raw_model = (
        os.environ.get("GEM_DEV_ADK_MODEL")
        or os.environ.get("MODEL_NAME")
        or os.environ.get("PLE_MODEL_API")
        or os.environ.get("MODEL_API")
        or "gemini-3.5-flash-lite"
    )
    for prefix in ("openai/", "google-cloud/", "gemini/", "anthropic/"):
        if raw_model.startswith(prefix):
            raw_model = raw_model[len(prefix):]
            break

    default_prompt = (
        "Read this engineering drawing sheet carefully and extract all concrete technical details "
        "verbatim with units: sheet number/title, room dimensions, structural grid spacing and offsets, "
        "elevations/heights, equipment/cabinet counts and schedule tables, MEP routes/clearances/sizes, "
        "sprinkler/column coordinates, callouts, and notes. Do not guess missing values; explicitly mark "
        "anything unreadable."
    )
    user_prompt = (question or "").strip() or default_prompt

    payload = {
        "model": raw_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        return _err(f"Vision endpoint returned HTTP {exc.code}: {err_body}", model=raw_model, endpoint=endpoint)
    except Exception as exc:
        return _err(f"Vision request failed for '{file_path}': {exc}", model=raw_model, endpoint=endpoint)

    choices = body.get("choices") or []
    analysis = ""
    if choices:
        msg = choices[0].get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            analysis = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict)).strip()
        else:
            analysis = str(content or "").strip()
    if not analysis:
        return _err("Vision endpoint returned an empty response.", model=raw_model, file_path=file_path)

    return _ok(
        f"Inspected image sheet '{file_path}'.",
        file_path=file_path,
        model=raw_model,
        mime_type=mime,
        bytes=len(raw_bytes),
        analysis=analysis,
    )