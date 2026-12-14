"""
Generate the 3 required Stage 1 Writeup figures for GooglePLE:
1. figures/architecture_diagram.png
2. figures/score_vs_cost.png
3. figures/failure_breakdown.png

Usage:
    python figures/generate_figures.py
    python figures/generate_figures.py --results-json path/to/dev_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

    # Nodes
    _draw_box(ax, 0.03, 0.50, 0.14, 0.15, "init_run", "raw prompt & run_id", "#e2e8f0")
    _draw_box(ax, 0.22, 0.66, 0.19, 0.16, "solverAgent", "pint, Python, PDF/DXF/IFC4", "#dbeafe", ec="#1d4ed8")
    _draw_box(ax, 0.22, 0.34, 0.19, 0.16, "developerAgent", "workspace I/O, custom_tools/", "#dcfce7", ec="#15803d")
    _draw_box(ax, 0.46, 0.50, 0.13, 0.15, "parallel_join", "fan-in state", "#e2e8f0")
    _draw_box(ax, 0.63, 0.50, 0.16, 0.15, "manager_review", "quality & completeness", "#fef3c7", ec="#b45309")
    _draw_box(ax, 0.83, 0.50, 0.14, 0.15, "evaluator", "check gaps / errors", "#ede9fe", ec="#6d28d9")

    _draw_box(ax, 0.45, 0.11, 0.18, 0.15, "collaboration_router", "targeted follow-up", "#f1f5f9", ec="#475569")
    _draw_box(ax, 0.72, 0.11, 0.18, 0.15, "evolution_step", "telemetry + rule/tool fix", "#fee2e2", ec="#b91c1c")
    _draw_box(ax, 0.83, 0.75, 0.14, 0.12, "finalize_output", "clear checkpoint", "#d1fae5", ec="#047857")

    # Edges
    _arrow(ax, 0.17, 0.60, 0.22, 0.73)
    _arrow(ax, 0.17, 0.55, 0.22, 0.42)
    _arrow(ax, 0.315, 0.66, 0.315, 0.50, label="AgentTool / notes.md", color="#475569", ls="--")
    _arrow(ax, 0.41, 0.73, 0.46, 0.60)
    _arrow(ax, 0.41, 0.42, 0.46, 0.55)
    _arrow(ax, 0.59, 0.575, 0.63, 0.575)
    _arrow(ax, 0.79, 0.575, 0.83, 0.575)

    # Evaluator outcomes
    _arrow(ax, 0.90, 0.65, 0.90, 0.75, label="done", color="#047857")
    _arrow(ax, 0.87, 0.50, 0.81, 0.26, label="evolve", color="#b91c1c")
    _arrow(ax, 0.83, 0.52, 0.63, 0.20, label="continue", color="#475569")
    _arrow(ax, 0.72, 0.185, 0.63, 0.185, label="retry", color="#b91c1c")
    _arrow(ax, 0.45, 0.185, 0.315, 0.34, label="developer / solver", color="#475569")

    # Guardrail banner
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


def make_score_vs_cost(out_path: Path, data: Dict[str, Any]) -> None:
    models = data.get("models", [
        {"name": "gemma-4 (local)", "cost": 0.05, "score": 0.31, "family": "Gemma"},
        {"name": "gemini-3.8-flash", "cost": 1.80, "score": 0.44, "family": "Gemini"},
        {"name": "gemini-3.1-pro", "cost": 6.50, "score": 0.56, "family": "Gemini"},
        {"name": "gemini-4-neon", "cost": 13.00, "score": 0.61, "family": "Gemini"},
    ])
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    xs = [m["cost"] for m in models]
    ys = [m["score"] for m in models]
    ax.plot(xs, ys, linestyle="--", color="#94a3b8", linewidth=1.2, zorder=1)
    ax.scatter(xs, ys, s=95, color="#2563eb", edgecolors="#1e3a8a", zorder=3)

    for m in models:
        ax.annotate(
            f"{m['name']}\n({m['score']:.2f})",
            (m["cost"], m["score"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
            color="#0f172a",
        )

    ax.axhline(0.138, color="#dc2626", linestyle=":", linewidth=1.2, label="Stage 2 qualification floor (0.138)")
    ax.set_title("Dev-Set Mean Score vs. Average Cost per Task (29 Public Tasks)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Average Cost per Task (USD, replace with eval/run.py results)")
    ax.set_ylabel("Mean Dev Score (0.0 - 1.0)")
    ax.set_ylim(0, max(0.75, max(ys) + 0.12))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def make_failure_breakdown(out_path: Path, data: Dict[str, Any]) -> None:
    categories = data.get("failure_categories", [
        "Dropped / Mismatched Units",
        "Misread Drawing / Spec",
        "Wrong Code Clause",
        "Tool Schema / JSON Error",
        "Early Stopping / Unverified",
    ])
    baseline = data.get("baseline_failures", [6, 7, 5, 8, 6])
    final = data.get("final_failures", [1, 3, 2, 0, 1])

    x = np.arange(len(categories))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    b1 = ax.bar(x - width / 2, baseline, width, label="Baseline Harness", color="#fca5a5", edgecolor="#b91c1c")
    b2 = ax.bar(x + width / 2, final, width, label="Hardened GooglePLE", color="#93c5fd", edgecolor="#1d4ed8")

    ax.bar_label(b1, padding=2, fontsize=8.5)
    ax.bar_label(b2, padding=2, fontsize=8.5)

    ax.set_title("Dev-Set Failure Breakdown Across 29 Tasks (Replace Counts After eval/run.py)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Failure Count")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18, ha="right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 1 Writeup figures.")
    parser.add_argument("--results-json", default=None, help="Optional JSON file with measured dev scores/failures.")
    args = parser.parse_args()

    data: Dict[str, Any] = {}
    if args.results_json:
        data = json.loads(Path(args.results_json).read_text(encoding="utf-8"))

    make_architecture_diagram(OUT_DIR / "architecture_diagram.png")
    make_score_vs_cost(OUT_DIR / "score_vs_cost.png", data)
    make_failure_breakdown(OUT_DIR / "failure_breakdown.png", data)
    print(f"Generated figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
