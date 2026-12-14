# Self-Evolving Peer-Agent Harness for Physical-Engineering's Last Exam

* **GitHub Repository:** `[https://github.com/<your-username>/<your-repo>]`
* **Commit SHA (40 chars):** `[<40-char git rev-parse HEAD>]`
* **Target Stage 2 Model (`submission.yaml`):** `google-cloud/gemini-3.8-flash` (native `agy` private-set baseline: `0.275`)
* **Local Dev Judge (`JUDGE_MODEL`):** `[e.g., gemma-4 / official PLE judge]`

**Headline Finding:** Across the 29 public Physical-Engineering's Last Exam (PLE) dev tasks, pairing a direct parallel **`solverAgent` + `developerAgent`** team with a post-execution **`managerAgent` quality reviewer**, strict **tool argument coercion** (`tool_validation.py`), and **telemetry-driven evolution** (`agent_evolution.py`) improved dev accuracy from **`[Baseline Score]`** to **`[Final Score]`** at **`[Avg Cost / Task]`** while eliminating **`[X]%`** of tool-schema and unit-conversion failures.

## 1. Architecture

Our harness (`AGI` / `autonomous_agent_team`) runs a checkpointed **Google ADK v2.0.0 `Workflow`** (`agent.py`) over `serve.py` / `harness.py` in offline Stage 2 mode (`PLE_OFFLINE=1`):

1. **`init_run` & Parallel Specialist Start:** Sends the raw user goal directly to `solverAgent` (`solver_tools.py`: `pint` unit conversion, `numpy`/`scipy`/`sympy`, `pdfplumber`, `openpyxl`, `ezdxf`, `ifcopenshell`) and `developerAgent` (`developer_tools.py` + `custom_tools/` hot-loader) in parallel (`solver_parallel_step`, `developer_parallel_step`) with zero upfront manager framing.
2. **Post-Execution Quality Review (`manager_review_step`):** `managerAgent` (without `AgentTool`) inspects specialist outputs, shared `notes/<agent>/notes.md`, and telemetry against the original goal, emitting `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.
3. **Self-Healing Evolution Loop (`collaboration_evaluator` -> `evolution_step`):** On tool or step errors, `evolution_step` inspects `.agent_state/agent_telemetry.jsonl`, builds missing `custom_tools/` or adds behavioral rules via `evolve_agent_behavior`, and routes `"retry"` back through `collaboration_router`.

![System Architecture Diagram](figures/architecture_diagram.png)

## 2. Engineering Reasoning

* **Task Analyzed:** `[Insert Dev Task ID & Title, e.g., MECH-04: Chilled-Water Piping & Clash-Free Routing]`
* **Licensed Engineer Workflow:** (1) Inventory drawing sheets and spec sections; (2) extract structural grid offsets and ceiling plenum clearances; (3) size piping/flow rates with consistent units; (4) route MEP elements avoiding structural beams and sprinkler heads; (5) run clash detection and sign off.
* **Agent Trajectory:**
  * *Where reasoning held up:* `[Describe which tools—e.g., inspect_pdf_drawing, convert_units, check_ifc_model—successfully mirrored the engineer's checks]`.
  * *Where it took shortcuts / failed initially:* `[Describe initial shortcut, e.g., assuming default ceiling height or skipping AABB clash verification]`.
  * *How the harness fixed it:* `[Describe how verify_engineering_deliverable / manager_review_step caught the gap]`.

## 3. Insight & Failure Analysis

![Dev-Set Failure Breakdown](figures/failure_breakdown.png)

| Failure Mode | Count (Baseline) | Count (Final Harness) | Root Cause & Mitigation |
| :--- | :--- | :--- | :--- |
| **Dropped / Mismatched Units** | `[N]` | `[N]` | Enforced `convert_units` (`pint`) + Python scripts instead of mental math. |
| **Misread Drawing / Spec Callout** | `[N]` | `[N]` | Added `inspect_pdf_drawing` + `inspect_dxf_geometry` multi-page search. |
| **Wrong Code Clause / Table Lookup** | `[N]` | `[N]` | Added structured `inspect_spreadsheet` + `notes.md` cross-checking. |
| **Tool Schema / JSON Type Errors** | `[N]` | `[N]` | `tool_validation.py` + `Literal`/`Field` constraints + `*_workspace_file` wrappers. |
| **Early Stopping / Unverified Output** | `[N]` | `[N]` | Added `verify_engineering_deliverable` + `manager_review_step` gate. |

### Controlled Ablations
* **Baseline (single-agent prompt, no `solver_tools`):** `[Score A]`
* **+ `tool_validation.py` + `*_workspace_file` wrappers:** `[Score B]` (`+[delta]`)
* **+ `solverAgent` (`pint`, `ifcopenshell`, `ezdxf`, `pdfplumber`, verification gate):** `[Score C]` (`+[delta]`)
* **+ `manager_review_step` + `evolution_step` retry loop:** `[Score D]` (`+[delta]`)
* **What Failed:** `[Document 1–2 ideas you tried that did NOT improve dev score or increased cost without accuracy gains, e.g., giving managerAgent AgentTool delegation caused redundant upfront planning and nested loops]`.

## 4. Efficiency & Scaling

![Dev-Set Score vs. Compute Budget](figures/score_vs_cost.png)

* **Pareto-Frontier Strategy (`google-cloud/gemini-3.8-flash`):** Rather than paying frontier-tier per-token pricing on `3`-way parallel rounds, we target `google-cloud/gemini-3.8-flash` (`0.275` native `agy` baseline, ~2x the `0.138` Stage 2 Pareto floor) and rely on deterministic `solver_tools.py`, `tool_validation.py`, and workspace-first verification to push accuracy upward at low cost.
* **Budget & Plateau Analysis:** Accuracy climbed from 1 to `[K]` collaboration rounds (`_MAX_COLLAB_ROUNDS=6`, `_MAX_EVOLUTION_PASSES=2`) and plateaued around `[Score]` at `[Token/Cost Budget]`.
* **Remaining Headroom:** `[Estimate remaining headroom—e.g., dense 3D spatial reasoning on IFC4 models or specialized FEA/circuit solvers in custom_tools/]`.

## 5. Cross-Model Generalizability

| Model Tested | Family | Dev Mean Score | Avg Tokens / Task | Avg Cost / Task | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `[e.g., gemma-4 (local)]` | Gemma | `[Score]` | `[Tokens]` | `\$0.00 (local)` | `[Observations on tool-calling & unit adherence]` |
| `google-cloud/gemini-3.8-flash` | Gemini | `[Score]` *(native `agy`: 0.275)* | `[Tokens]` | `\$[Cost]` | Target Stage 2 Pareto-frontier model; low token cost under parallel fan-out. |
| `[Optional 3rd model]` | `[Family]` | `[Score]` | `[Tokens]` | `\$[Cost]` | `[Observations]` |

* **Universal Wins:** `[Changes that helped every model, e.g., tool_validation.py type coercion, *_workspace_file wrappers, and pint unit conversion]`.
* **Model-Specific Effects:** `[Changes that helped smaller open-weight models vs. frontier models]`.

## 6. Conclusion & Reproducibility

* `uv run python -m kit check ../GooglePLE` passed: `[Yes / Date]`
* `uv run python eval/run.py ../GooglePLE` + `uv run python -m kit artifacts ../GooglePLE` passed: `[Yes / Date]`
* `artifacts/` is unpacked (`<= 512 MiB`, `<= 10,000` files, no symlinks or Git LFS).
