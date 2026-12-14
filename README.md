# GooglePLE: Self-Evolving Multi-Agent Harness (`autonomous_agent_team`)

An autonomous, self-evolving multi-agent harness built on **Google ADK Python v2.0.0** (`google.adk`) and **LiteLLM** for **Physical-Engineering's Last Exam (PLE)**. It pairs parallel specialist agents (`solverAgent` and `developerAgent`) with a post-execution Goal & Impact Reviewer (`managerAgent`), strict tool argument coercion, live telemetry, and runtime tool/behavior evolution.

## Architecture Overview

| File | Responsibility |
| :--- | :--- |
| `agent.py` | Defines `solverAgent`, `developerAgent` (with peer `AgentTool` links), `managerAgent` (evidence-gated Quality Reviewer), `custom_tools/` hot-loader, workspace-first candidate prompts, and the checkpointed ADK `Workflow` (`root_agent` / `app`). |
| `solver_tools.py` | Physical-engineering tools for `solverAgent`: `pint` unit conversion, Python physics/math execution, PDF drawing/annotation/vector inspection, `.docx` + comment extraction, `.xlsx`/`.csv`, CAD `.dxf`, IFC4 clash checking, and deliverable verification. |
| `developer_tools.py` | Workspace-sandboxed file I/O (`*_workspace_file` wrappers bound to `DEFAULT_WORKSPACE`), shell/background jobs, testing, linting, profiling, system metrics, HTTP, Git, and PostgreSQL tools. |
| `notes_tools.py` | Thread-safe per-agent Markdown notes under `notes/<agent_name>/notes.md` for cross-agent knowledge sharing. |
| `agent_evolution.py` | Logs tool/agent telemetry to `.agent_state/agent_telemetry.jsonl` and persists live behavioral rules in `.agent_state/evolution_state.json`. |
| `tool_validation.py` | Enforces `Annotated`/`Field`/`Literal` constraints, validates `*_json` payloads, coerces LLM type mismatches, and strips unexpected keyword arguments. |
| `harness.py` | Standalone & PLE runner wrapping `app` via ADK `Runner` and `InMemorySessionService`. |
| `serve.py` | WebSocket server binding `0.0.0.0:$PORT` for PLE Stage 2 evaluation. |
| `submission.yaml` | PLE competition config (`model_api: google-cloud/gemini-3.8-flash`, `install`, `serve`). |
| `WRITEUP.md` & `figures/` | Kaggle Stage 1 Writeup (< 2,000 words) and 3 required figures (`architecture_diagram.png`, `score_vs_cost.png`, `failure_breakdown.png`). |

---

## 1. Install

### Prerequisites

- **Python 3.10+** (3.12 recommended)
- **LLM backend**: Google AI Studio API key (`GEMINI_API_KEY`), another OpenAI/Anthropic/Gemini API, or a local server (`llama.cpp`'s `llama-server`)
- **`uv`** (`curl -LsSf https://astral.sh/uv/install.sh | sh` then `source "$HOME/.local/bin/env"`) and **Docker** (~10–15 GB free disk) for running the 29-task PLE dev suite
- **Git** (used by `developer_tools.py` via `GitPython`)

### Python Environment & Dependencies

If you use Anaconda/Miniconda, deactivate `base` first so `adk` and `pip` resolve inside `.venv`:

```bash
conda deactivate 2>/dev/null || true
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Optional tools used by specific `developer_tools.py` functions:

```bash
pip install pytest pytest-cov hypothesis pylint mypy bandit radon pdoc line_profiler
pip install alembic sqlalchemy psycopg2-binary
```

> **Note:** `run_load_test` requires `k6` on `PATH`; `backup_database`, `restore_database`, and `optimize_database` require `pg_dump` / `psql`.

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BASE_PATH` | `cwd` | Root workspace for files, `.agent_state/`, `custom_tools/`, and `notes/`. |
| `GEM_DEV_ADK_MODEL` | `openai/gemma4-local` | LiteLLM model ID (e.g., `openai/gemini-2.8-flash` or `openai/gemma-4`). |
| `GEM_DEV_ADK_API_BASE` | `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` / `ANTHROPIC_BASE_URL` / `http://127.0.0.1:8080/v1` | OpenAI-compatible or Stage 2 proxy inference endpoint URL. |
| `GEM_DEV_ADK_API_KEY` | `OPENAI_API_KEY` / `MODEL_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` / `local` | API key passed to `LiteLlm`. |
| `PLE_MODEL_API` | *(unset)* | Sponsored `google-cloud/<id>` model override passed to `harness.py` / `serve.py`. |
| `PLE_MAX_COLLAB_ROUNDS` | `6` | Maximum specialist + reviewer collaboration rounds per task. |
| `PLE_MAX_EVOLUTION_PASSES` | `2` | Maximum `evolution_step` self-healing passes per task. |
| `HF_TOKEN` | *(unset)* | Hugging Face read token for downloading the gated PLE dev dataset. |
| `PORT` | `8080` | Port for `serve.py` WebSocket server. |
| `GEM_DEV_MAX_SHELL_CHARS` | `8000` | Max stdout/stderr characters returned inline before saving to `.agent_state/last_shell.log`. |
| `NOTES_BASE_PATH` | `BASE_PATH` or `cwd` | Override directory for `notes/<agent>/notes.md`. |
| `DATABASE_URL` | *(unset)* | SQLAlchemy connection string for `validate_database_schema`. |

---

## 2. Run Locally (Without Docker)

### Option A — Google AI Studio (`gemini-2.8-flash`)

```bash
export BASE_PATH="$(pwd)"
export GEMINI_API_KEY="<your-ai-studio-api-key>"
export GEM_DEV_ADK_API_KEY="$GEMINI_API_KEY"
export GEM_DEV_ADK_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
export GEM_DEV_ADK_MODEL="openai/gemini-2.8-flash"
```

### Option B — Local `llama-server`

```bash
./llama.cpp/build/bin/llama-server \
  -m "./gguf_out/gemma-4-E2B_q4_0-it.gguf" \
  --alias "gemma-4" \
  --host 127.0.0.1 \
  --port 8080 \
  -c 128000 \
  -ngl 0 \
  --jinja \
  --metrics
```

```bash
export BASE_PATH="$(pwd)"
export GEM_DEV_ADK_MODEL="openai/gemma-4"
export GEM_DEV_ADK_API_BASE="http://127.0.0.1:8080/v1"
```

### Launch Mode

```bash
# Single task via harness.py
.venv/bin/python harness.py \
  --workspace "$(pwd)" \
  --prompt "Inspect the structural drawings and verify beam-to-duct clearances."

# Or interactive ADK Web UI (http://127.0.0.1:8005 -> select AGI)
.venv/bin/adk web --port 8005

# Or ADK Terminal CLI
.venv/bin/adk run .
```

### Execution Flow

1. **`init_run` -> Parallel Specialists:** `init_run` records `original_prompt` and `run_id`, then dispatches the raw prompt directly to `developer_parallel_step` and `solver_parallel_step` (3 parallel attempts by default, each inspecting the workspace and `notes.md` first before creating files or mocks), joining at `parallel_join`.
2. **Evidence-Gated Review (`manager_review_step`):** `managerAgent` inspects specialist outputs, `notes.md`, and telemetry, requiring concrete passing execution/test `EVIDENCE` before returning `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.
3. **Context-Preserving Follow-Up (`collaboration_evaluator` -> `collaboration_router`):** Loops up to `_MAX_COLLAB_ROUNDS` (default `6`) while carrying forward prior-round summaries and `notes.md` references so follow-up rounds build on verified deliverables.
4. **Self-Healing Retry (`evolution_step`):** On step errors, `evolution_step` (up to `_MAX_EVOLUTION_PASSES`, default `2`) inspects `.agent_state/agent_telemetry.jsonl`, builds missing `custom_tools/`, or adds behavioral rules via `evolve_agent_behavior`, then routes `"retry"` back through `collaboration_router`.

---

## 3. Monitor

Every tool call is logged by `telemetry_after_tool_callback` (`agent_evolution.py`):

- **Telemetry log:** `.agent_state/agent_telemetry.jsonl`
- **Evolved rules & history:** `.agent_state/evolution_state.json`
- **Workflow checkpoints:** `.agent_state/workflow_checkpoints.json`
- **Shell & job logs:** `.agent_state/last_shell.log` and `.agent_state/jobs/<job_id>.log`
- **Shared agent notes:** `notes/<agent_name>/notes.md`

```bash
tail -f .agent_state/agent_telemetry.jsonl
grep '"status": "error"' .agent_state/agent_telemetry.jsonl
cat .agent_state/evolution_state.json
```

---

## 4. Troubleshoot

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `ImportError: cannot import name '_ExtendedAttributes'` | `adk` resolved to Anaconda `base` instead of `.venv`. | Run `conda deactivate`, then launch `.venv/bin/adk web --port 8005`. |
| `ImportError: LiteLLM support requires: pip install google-adk[extensions]` | Missing `extensions` extra (or unquoted `[extensions]` in zsh). | Run `.venv/bin/pip install "google-adk[extensions]"`. |
| `Cannot connect to the Docker daemon` | Docker daemon is not running. | Start Docker Desktop (`open -a Docker`) or Colima/OrbStack before running `kit check` / `eval/run.py`. |
| `No space left on device` / `brew` compiling Go/QEMU on macOS 12 | Homebrew has no bottles for macOS 12 and fills disk compiling from source. | Run `brew cleanup --prune=all && rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew`; use a prebuilt Docker Desktop `.dmg` or run `eval/run.py` on a Linux VM with ~15 GB free disk. |
| `GatedRepoError` from Hugging Face | Dataset access not granted or `HF_TOKEN` unset. | Request access at `huggingface.co/datasets/google/physical-engineerings-last-exam` and `export HF_TOKEN="hf_..."`. |
| `zsh: command not found: #` or `export: not valid` | Interactive `zsh` does not ignore `#` comments on command lines. | Paste commands without inline `#` comments. |
| `Read-only file system` in container | `/opt/harness` is read-only in PLE Stage 2. | `agent.py` automatically falls back to `/tmp/agi_agent_state`. |
| `Access denied: path '...' is outside base path` | `developer_tools.py` blocks path traversal outside `BASE_PATH`. | Set `BASE_PATH` to the project root, or pass `--workspace` to `harness.py`. |
| Stale workflow state after a crash | Incomplete run in `.agent_state/workflow_checkpoints.json`. | Delete the `run_id` entry or remove `.agent_state/workflow_checkpoints.json`. |

---

## 5. Improve

- **Runtime plugins (`custom_tools/`):** Add `.py` modules and call `register_tool(module_name, function_name, target_agents=["all"])`, or wrap CLI tools via `register_command_tool`.
- **Safe prompt evolution:** Use `evolve_agent_behavior(agent_name, behavior_rule, reason)` and `rollback_agent_behavior(agent_name, steps=1)`.
- **Codebase hardening:** Add `pytest` coverage for `tool_validation.py`, `solver_tools.py`, and `agent_evolution.py`, and add size rotation for `.agent_state/agent_telemetry.jsonl`.

---

## 6. PLE Competition Evaluation & Submission Guide

### Official Links
- Competition: `https://www.kaggle.com/competitions/physical-engineerings-last-exam`
- Guide & Rules: `https://ple-bench.com/competition/guide`
- Kit & Dataset: `https://github.com/google-research/ple` and `https://huggingface.co/datasets/google/physical-engineerings-last-exam`

### Stage 1: Writeup Qualification Gate (100 Points, Top 100 Advance)
Entries must pass `uv run python -m kit check` and `uv run python -m kit artifacts` before scoring on the Stage 1 Writeup Rubric (`<= 2,000` words, written for an ML researcher):

| Criterion | Points | What Judges Look For |
| :--- | :--- | :--- |
| **Insight & Failure Analysis** | 25 | Real dev-set failures (misread callouts, wrong code clauses, unit errors, early stopping), controlled ablations, and failed ideas. |
| **Engineering Reasoning** | 25 | Concrete dev-task walkthrough comparing agent trajectory vs. a licensed engineer (CAD/PDF reading, code tables, solvers). |
| **Cross-Model Generalizability** | 15 | 29 dev-task comparison across >= 2 models (ideally different families) in a Writeup table; commit one target `google-cloud/<id>` in `submission.yaml`. |
| **Efficiency & Scaling** | 20 | Dev score vs. compute budget (calls, tokens, runtime, parallel attempts), marking accuracy plateau and headroom. |
| **Clarity & Visuals** | 15 | Headline finding near the top, `<= 2,000` words, and 3 required figures: (1) architecture diagram, (2) score-vs-cost plot, (3) dev-set failure breakdown. |

### Stage 2: Hidden Test Evaluation (56 Tasks x 3 Runs = 168 Runs)
Top 100 finalists are evaluated across **56 hidden test tasks** (6 Structural, 9 Civil, 18 Electrical, 23 Mechanical):
1. **Build & Smoke Test:** Clones your commit, runs `install` once in `debian:bookworm` (30-min timeout, `/opt/harness` `<= 2 GiB` compressed), and verifies `serve` binds `0.0.0.0:$PORT` within 120s, writes a test file, and sends `done`.
2. **Reproducibility Check:** Grades committed `artifacts/` on the 29 public dev tasks and re-runs a random dev sample live. **Do not modify `agent.py`, `solver_tools.py`, `harness.py`, or `serve.py` after running `eval/run.py`.**
3. **Isolated Execution:** Each task runs in a container with **2 CPUs, 4 GB RAM, read-only `/opt/harness`, writable 1 GB `/tmp` and `$HOME`, and a 6-hour limit** over WebSocket. Verification scripts check quantitative/CAD/IFC constraints while `Claude Opus 5.5` grades open-ended deliverables (`0.0`–`1.0`; unrecovered crashes/timeouts score `0.0`).
4. **Proxy & Prize Ranking:** Stage 2 blocks custom `.env` API keys, external model servers, and web search; Google injects sponsored credentials via `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` / `GOOGLE_GEMINI_BASE_URL`. Finalists must achieve a **mean score >= 0.138** to qualify for the performance-cost Pareto frontier; the top 3 systems on the frontier (ranked by mean score) win prizes.

### Sponsored Models (`model_api` in `submission.yaml`)

| `model_api` Identifier | Model Name | Family |
| :--- | :--- | :--- |
| `google-cloud/gemini-4-carbon` | Gemini 4 Carbon | Gemini |
| `google-cloud/gemini-4-neon` | Gemini 4 Neon | Gemini |
| `google-cloud/gemini-4-hydrogen` | Gemini 4 Hydrogen | Gemini |
| `google-cloud/gemini-4-argon` | Gemini 4 Argon | Gemini |
| `google-cloud/gemini-3.8-flash` | Gemini 3.8 Flash *(current target)* | Gemini |
| `google-cloud/gemini-3.1-pro-preview` | Gemini 3.1 Pro (Preview) | Gemini |
| `google-cloud/gemma-4-26b` | Gemma 4 26B A4B | Gemma (Open-Weight) |
| `google-cloud/claude-opus-5-5` | Claude Opus 5.5 | Claude |
| `google-cloud/gpt-oss-120b` | gpt-oss 120B | Open-Weight |
| `google-cloud/glm-5.2` | GLM 5.2 | GLM (Open-Weight) |
| `google-cloud/llama-4-maverick` | Llama 4 Maverick 17B 128E | Llama (Open-Weight) |

### Submission Steps
1. **Clone `google-research/ple` alongside `GooglePLE`** (keep `ple` as a sibling directory `../ple`, not inside `GooglePLE/`):
   ```bash
   git clone https://github.com/google-research/ple.git
   cd ple
   uv sync
   ```
2. **Validate, generate `artifacts/` (29 dev tasks), and verify:**
   ```bash
   export HF_TOKEN="hf_..."
   export MODEL_PROXY_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
   export MODEL_PROXY_KEY="$GEMINI_API_KEY"

   uv run python -m kit check ../GooglePLE
   uv run python eval/run.py ../GooglePLE
   uv run python -m kit artifacts ../GooglePLE
   ```
   *(Ensure `artifacts/` is unpacked, `<= 512 MiB`, and `<= 10,000` files with no Git LFS or symlinks; test across >= 2 models, generate the 3 figures via `python figures/generate_figures.py`, and document your local model and judge setup in `WRITEUP.md`.)*
3. **Commit and push in one commit** (code, `submission.yaml`, `serve.py`/`harness.py`, Apache-2.0/MIT `LICENSE`, and unpacked `artifacts/`):
   ```bash
   git -C ../GooglePLE add -A
   git -C ../GooglePLE commit -m "PLE harness submission"
   uv run python -m kit check ../GooglePLE
   git -C ../GooglePLE push origin main
   git -C ../GooglePLE rev-parse HEAD
   ```
   *(Push to a personal GitHub repo; if private during the competition, install the `ple-submission` GitHub App and make it public at competition close.)*
4. **Submit via Kaggle Writeups:** Open the **Writeups** tab on Kaggle, click **New Writeup**, attach your GitHub repo under **Project Links**, paste the 40-character commit SHA at the top, and click **Submit**. *(Direct submission on `ple-bench.com` is closed.)*
