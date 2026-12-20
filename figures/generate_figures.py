"""
Generate the 3 required Stage 1 Writeup figures for GooglePLE:
1. figures/architecture_diagram.png
2. figures/score_vs_cost.png
3. figures/failure_breakdown.png

Usage:
    python figures/generate_figures.py
    python figures/generate_figures.py --artifacts-dir artifacts
    python figures/generate_figures.py --artifacts-dir artifacts --extra-results ../model2_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 10,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
})

OUT_DIR = Path(__file__).resolve().parent


def _draw_box(ax, x, y, w, h, title, subtitle, fc, ec="#1e293b", text_color="#0f172a"):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.63,
        title,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color=text_color,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=8,
            color=text_color,
        )


def _arrow(ax, x1, y1, x2, y2, label="", color="#334155", rad=0.0, ls="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.5,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=2,
            shrinkB=2,
        ),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if rad != 0.0:
            my += 0.05 if rad > 0 else -0.05
        ax.text(
            mx,
            my + 0.02,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
            color=color,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=200)
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.95,
        "GooglePLE Autonomous Peer-Agent Workflow (ADK v2.0.0)",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.905,
        "Direct parallel execution -> post-execution manager review -> telemetry-driven evolution retry",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#475569",
    )

    _draw_box(ax, 0.03, 0.50, 0.14, 0.15, "init_run", "raw prompt & run_id", "#e2e8f0")
    _draw_box(ax, 0.22, 0.66, 0.19, 0.16, "solverAgent", "pint, Python, PDF/DXF/IFC4", "#dbeafe", ec="#1d4ed8")
    _draw_box(ax, 0.22, 0.34, 0.19, 0.16, "developerAgent", "workspace I/O, custom_tools/", "#dcfce7", ec="#15803d")
    _draw_box(ax, 0.46, 0.50, 0.13, 0.15, "parallel_join", "fan-in state", "#e2e8f0")
    _draw_box(ax, 0.63, 0.50, 0.16, 0.15, "manager_review", "quality & completeness", "#fef3c7", ec="#b45309")
    _draw_box(ax, 0.83, 0.50, 0.14, 0.15, "evaluator", "check gaps / errors", "#ede9fe", ec="#6d28d9")

    _draw_box(ax, 0.45, 0.11, 0.18, 0.15, "collaboration_router", "targeted follow-up", "#f1f5f9", ec="#475569")
    _draw_box(ax, 0.72, 0.11, 0.18, 0.15, "evolution_step", "telemetry + rule/tool fix", "#fee2e2", ec="#b91c1c")
    _draw_box(ax, 0.83, 0.75, 0.14, 0.12, "finalize_output", "clear checkpoint", "#d1fae5", ec="#047857")

    _arrow(ax, 0.17, 0.60, 0.22, 0.73)
    _arrow(ax, 0.17, 0.55, 0.22, 0.42)
    _arrow(ax, 0.315, 0.66, 0.315, 0.50, label="AgentTool / notes.md", color="#475569", ls="--")
    _arrow(ax, 0.41, 0.73, 0.46, 0.60)
    _arrow(ax, 0.41, 0.42, 0.46, 0.55)
    _arrow(ax, 0.59, 0.575, 0.63, 0.575)
    _arrow(ax, 0.79, 0.575, 0.83, 0.575)

    _arrow(ax, 0.90, 0.65, 0.90, 0.75, label="done", color="#047857")
    _arrow(ax, 0.87, 0.50, 0.81, 0.26, label="evolve", color="#b91c1c")
    _arrow(ax, 0.83, 0.52, 0.63, 0.20, label="continue", color="#475569")
    _arrow(ax, 0.72, 0.185, 0.63, 0.185, label="retry", color="#b91c1c")
    _arrow(ax, 0.45, 0.185, 0.315, 0.34, label="developer / solver", color="#475569")

    ax.text(
        0.5,
        0.03,
        "Cross-cutting guardrails: tool_validation.py (Literal/Field/JSON coercion)  |  "
        "agent_evolution.py (agent_telemetry.jsonl)  |  workflow_checkpoints.json",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="#e2e8f0", ec="#cbd5e1"),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _extract_tasks_from_results(raw: Any) -> Tuple[List[Dict[str, Any]], str]:
    """Normalize `artifacts/results.json` into a list of task dicts + model label."""
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)], ""
    if isinstance(raw, dict):
        model_label = str(
            raw.get("model")
            or raw.get("model_api")
            or raw.get("name")
            or ""
        )
        for key in ("tasks", "results", "runs", "items"):
            val = raw.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)], model_label
    return [], ""


def _summarize_results_file(path: Path, fallback_name: str = "") -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    tasks, model_label = _extract_tasks_from_results(raw)
    if not tasks and isinstance(raw, dict) and ("mean_score" in raw or "score" in raw):
        return {
            "name": model_label or fallback_name or path.stem,
            "score": float(raw.get("mean_score", raw.get("score", 0.0))),
            "cost": float(raw.get("mean_cost_usd", raw.get("cost_per_task", raw.get("cost", 0.0)))),
            "tasks": [],
        }
    if not tasks:
        return None

    scores = []
    costs = []
    for t in tasks:
        s = t.get("score", t.get("reward", 0.0))
        c = t.get("cost_usd", t.get("cost", 0.0))
        scores.append(float(s or 0.0))
        costs.append(float(c or 0.0))
        if not model_label and t.get("model"):
            model_label = str(t["model"])

    return {
        "name": model_label or fallback_name or path.stem,
        "score": float(np.mean(scores)),
        "cost": float(np.mean(costs)),
        "tasks": tasks,
    }


def _categorize_failures(tasks: List[Dict[str, Any]]) -> Tuple[List[str], List[int]]:
    categories = [
        "Units / Math Error",
        "Drawing / Spec / IFC",
        "Code Clause / Rubric",
        "Tool / Runtime Error",
        "Incomplete / Early Stop",
    ]
    counts = [0, 0, 0, 0, 0]
    for t in tasks:
        score = float(t.get("score", t.get("reward", 0.0)) or 0.0)
        if score >= 0.8:
            continue
        blob = " ".join(
            str(t.get(k, "") or "")
            for k in ("error", "reason", "feedback", "judge_feedback", "status", "failure_reason")
        ).lower()
        if any(w in blob for w in ("unit", "pint", "mm", "inch", "kpa", "mpa", "calc", "arithmetic")):
            counts[0] += 1
        elif any(w in blob for w in ("dxf", "ifc", "pdf", "drawing", "cad", "sheet", "geometry")):
            counts[1] += 1
        elif any(w in blob for w in ("clause", "code", "aci", "aisc", "asce", "nec", "ashrae", "rubric")):
            counts[2] += 1
        elif any(w in blob for w in ("tool", "json", "traceback", "exception", "timeout", "error")):
            counts[3] += 1
        else:
            counts[4] += 1
    return categories, counts


def make_score_vs_cost(out_path: Path, data: Dict[str, Any], is_measured: bool) -> None:
    models = data.get("models", [
        {"name": "gemma-4 (local)", "cost": 0.05, "score": 0.31},
        {"name": "gemini-3.8-flash", "cost": 1.80, "score": 0.44},
        {"name": "gemini-3.1-pro", "cost": 6.50, "score": 0.56},
    ])
    models = sorted(models, key=lambda m: float(m["cost"]))

    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    xs = [float(m["cost"]) for m in models]
    ys = [float(m["score"]) for m in models]
    ax.plot(xs, ys, linestyle="--", color="#94a3b8", linewidth=1.2, zorder=1)
    ax.scatter(xs, ys, s=95, color="#2563eb", edgecolors="#1e3a8a", zorder=3)

    for m in models:
        ax.annotate(
            f"{m['name']}\n({m['score']:.3f}, ${m['cost']:.2f})",
            (m["cost"], m["score"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
            color="#0f172a",
        )

    ax.axhline(0.138, color="#dc2626", linestyle=":", linewidth=1.2, label="Stage 2 qualification floor (0.138)")
    ax.set_title("Dev-Set Mean Score vs. Average Cost per Task (29 Public Tasks)", fontsize=11, fontweight="bold")
    xlabel = "Average Cost per Task (USD)" if is_measured else "Average Cost per Task (USD, illustrative)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Dev Score (0.0 - 1.0)")
    ax.set_ylim(0, max(0.75, max(ys) + 0.14))
    ax.set_xlim(left=min(0.0, min(xs) - 0.1), right=max(xs) * 1.25 + 0.2)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_failure_breakdown(out_path: Path, data: Dict[str, Any], is_measured: bool) -> None:
    categories = data.get("failure_categories", [
        "Units / Math Error",
        "Drawing / Spec / IFC",
        "Code Clause / Rubric",
        "Tool / Runtime Error",
        "Incomplete / Early Stop",
    ])
    baseline = data.get("baseline_failures")
    final = data.get("final_failures", [1, 3, 2, 0, 1])

    x = np.arange(len(categories))
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    if baseline is not None:
        width = 0.36
        b1 = ax.bar(x - width / 2, baseline, width, label="Baseline Run", color="#fca5a5", edgecolor="#b91c1c")
        b2 = ax.bar(x + width / 2, final, width, label="GooglePLE", color="#93c5fd", edgecolor="#1d4ed8")
        ax.bar_label(b1, padding=2, fontsize=8.5)
        ax.bar_label(b2, padding=2, fontsize=8.5)
    else:
        width = 0.5
        b2 = ax.bar(x, final, width, label="GooglePLE Dev Run", color="#93c5fd", edgecolor="#1d4ed8")
        ax.bar_label(b2, padding=2, fontsize=8.5)

    title = "Dev-Set Failure Breakdown Across 29 Tasks" if is_measured else "Dev-Set Failure Breakdown (Illustrative)"
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Failure Count (Score < 0.80)")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 1 Writeup figures.")
    parser.add_argument("--results-json", default=None, help="Optional summary JSON with pre-aggregated model/failure data.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory containing `results.json` from `eval/run.py`.")
    parser.add_argument("--extra-results", nargs="*", default=[], help="Additional `results.json` files for multi-model comparison.")
    parser.add_argument("--baseline-results", default=None, help="Optional baseline `results.json` for failure comparison.")
    args = parser.parse_args()

    data: Dict[str, Any] = {}
    is_measured = False

    if args.results_json:
        p = Path(args.results_json)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            is_measured = True

    primary_path = Path(args.artifacts_dir) / "results.json"
    primary_summary = _summarize_results_file(primary_path, fallback_name="gemini-3.8-flash")
    if primary_summary is not None and not data:
        is_measured = True
        models = [{"name": primary_summary["name"], "cost": primary_summary["cost"], "score": primary_summary["score"]}]
        for extra in args.extra_results:
            ex = _summarize_results_file(Path(extra))
            if ex is not None:
                models.append({"name": ex["name"], "cost": ex["cost"], "score": ex["score"]})
        data["models"] = models
        cats, final_counts = _categorize_failures(primary_summary["tasks"])
        data["failure_categories"] = cats
        data["final_failures"] = final_counts

        if args.baseline_results:
            base = _summarize_results_file(Path(args.baseline_results))
            if base is not None and base["tasks"]:
                _, base_counts = _categorize_failures(base["tasks"])
                data["baseline_failures"] = base_counts

        print(
            f"Loaded measured dev results: {primary_summary['name']} | "
            f"mean_score={primary_summary['score']:.3f} | "
            f"mean_cost=${primary_summary['cost']:.3f}/task | "
            f"tasks={len(primary_summary['tasks'])}"
        )

    make_architecture_diagram(OUT_DIR / "architecture_diagram.png")
    make_score_vs_cost(OUT_DIR / "score_vs_cost.png", data, is_measured)
    make_failure_breakdown(OUT_DIR / "failure_breakdown.png", data, is_measured)
    print(f"Generated figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
