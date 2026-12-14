# Autonomous Multi-Agent Team (`autonomous_agent_team`)

An autonomous, self-evolving multi-agent system built on **Google ADK Python v2.0.0** (`google.adk`) and **LiteLLM**. It orchestrates three peer-collaborating agents (`managerAgent`, `solverAgent`, and `developerAgent`) in a checkpointed `Workflow` graph with automatic retries, strict tool argument coercion, live telemetry, runtime tool/behavior evolution, and a **Physical-Engineering's Last Exam (PLE)** harness.

## Architecture Overview

| File | Responsibility |
| :--- | :--- |
| `agent.py` | Defines `solverAgent`, `developerAgent` (with peer `AgentTool` links), `managerAgent` (post-execution Quality Reviewer), `custom_tools/` hot-loader, `_SKIP_DIRS`, and the ADK `Workflow` (`root_agent` / `app`). |
| `solver_tools.py` | Physical-engineering tools for `solverAgent`: `pint` unit conversion, Python physics/math execution, PDF drawing/spec inspection, `.xlsx`/`.csv`, CAD `.dxf`, IFC4 clash checking, and deliverable verification. |
| `developer_tools.py` | Workspace-sandboxed file I/O (`*_workspace_file` wrappers with `DEFAULT_WORKSPACE` bound), shell/background jobs, testing, linting, profiling, system metrics, HTTP, Git, and PostgreSQL tools. |
| `notes_tools.py` | Thread-safe per-agent Markdown notes stored under `notes/<agent_name>/notes.md` for cross-agent knowledge sharing. |
| `agent_evolution.py` | Logs tool/agent telemetry to `.agent_state/agent_telemetry.jsonl` and persists live instruction rules in `.agent_state/evolution_state.json`. |
| `tool_validation.py` | Enforces `Annotated`/`Field`/`Literal` constraints, validates `*_json` payloads, coerces LLM type mismatches, and strips unexpected keyword arguments. |
| `harness.py` | Standalone & PLE runner wrapping `app` via ADK `Runner` and `InMemorySessionService`. |
| `serve.py` | FastAPI/Uvicorn WebSocket server binding `0.0.0.0:$PORT` for PLE Stage 2 evaluation. |
| `submission.yaml` | PLE competition configuration (`model_api`, `entrypoint`, `harness`, `license`). |
| `WRITEUP.md` | Kaggle Stage 1 Writeup template covering all 5 rubric criteria (< 2,000 words). |

---

## 1. Install

### Prerequisites

- **Python 3.10+** (3.12 recommended)
- **Local or OpenAI-compatible LLM server** (e.g., `llama.cpp`'s `llama-server` at `http://127.0.0.1:8080/v1`)
- **Docker** (~10 GB free disk) and **`uv`** + **Harbor** (`uv tool install harbor==0.20.0 --with websockets`) if running the PLE dev evaluation suite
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
# Code quality, testing, docs, and profiling
pip install pytest pytest-cov hypothesis pylint mypy bandit radon pdoc line_profiler

# Database migrations and schema validation
pip install alembic sqlalchemy psycopg2-binary
```

> **Note on `k6` and PostgreSQL CLI:** `run_load_test` requires the `k6` binary on `PATH`; `backup_database`, `restore_database`, and `optimize_database` require `pg_dump` / `psql`.

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BASE_PATH` | `cwd` (current working directory) | Root workspace for files, `.agent_state/`, `custom_tools/`, and `notes/`. |
| `GEM_DEV_ADK_MODEL` | `openai/gemma4-local` | LiteLLM model ID (set to `openai/gemma-4` to match `--alias "gemma-4"` below). |
| `GEM_DEV_ADK_API_BASE` | `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` / `ANTHROPIC_BASE_URL` / `http://127.0.0.1:8080/v1` | OpenAI-compatible or Stage 2 proxy inference endpoint URL. |
| `GEM_DEV_ADK_API_KEY` | `OPENAI_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` / `local` | API key passed to `LiteLlm`. |
| `PLE_MAX_COLLAB_ROUNDS` | `6` | Maximum specialist + reviewer collaboration rounds per task. |
| `PLE_MAX_EVOLUTION_PASSES` | `2` | Maximum `evolution_step` self-healing passes per task. |
| `PLE_MODEL_API` | *(unset)* | Sponsored `google-cloud/<id>` model identifier override passed to `harness.py` / `serve.py`. |
| `HF_TOKEN` | *(unset)* | Hugging Face read token for downloading the gated PLE dev dataset. |
| `PORT` | `8080` | Port for `serve.py` WebSocket server. |
| `GEM_DEV_MAX_SHELL_CHARS` | `8000` | Max stdout/stderr characters returned inline before saving to `.agent_state/last_shell.log`. |
| `NOTES_BASE_PATH` | `BASE_PATH` or `cwd` | Override directory for `notes/<agent>/notes.md`. |
| `DATABASE_URL` | *(unset)* | SQLAlchemy connection string for `validate_database_schema`. |

---

## 2. Run

### Step 1: Start Your Local LLM Server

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

Export the matching model alias so LiteLLM targets `gemma-4` on `127.0.0.1:8080/v1`:

```bash
export BASE_PATH="$(pwd)"
export GEM_DEV_ADK_MODEL="openai/gemma-4"
export GEM_DEV_ADK_API_BASE="http://127.0.0.1:8080/v1"
```

### Step 2: Launch (Choose Mode)

**Option A — ADK Web UI (interactive development):**

```bash
.venv/bin/adk web --port 8005
```

Open `http://127.0.0.1:8005` in your browser and select the `AGI` app.

**Option B — ADK Terminal CLI:**

```bash
.venv/bin/adk run .
```

**Option C — Single Task via `harness.py`:**

```bash
.venv/bin/python harness.py \
  --workspace "$(pwd)" \
  --prompt "Inspect the structural drawings and verify beam-to-duct clearances."
```

### Step 3: PLE Dev Evaluation, Model Export & Reproducibility

1. **Exporting the Target `google-cloud/<id>` Model ID:**
   - **For Stage 2 submission:** Set `model_api` in `submission.yaml` to one of the 11 sponsored `google-cloud/<id>` identifiers (e.g., `google-cloud/gemini-3.1-pro-preview`, `google-cloud/gemini-4-carbon`, `google-cloud/gemma-4-26b`, or `google-cloud/claude-opus-5-5`). No `.env` file is needed—Stage 2's evaluator proxy supplies the key and endpoint (`MODEL_BASE_URL` / `OPENAI_BASE_URL`).
   - **When running with `kit/model_proxy` or testing locally:** Export the same model ID in your shell so `harness.py` / `serve.py` routes to it cleanly:

```bash
export PLE_MODEL_API="google-cloud/gemini-3.8-flash"
export GEM_DEV_ADK_MODEL="openai/google-cloud/gemini-3.8-flash"
```

2. **Reproducibility Rules (Stage 2 Verification):**
   - `eval/run.py` writes `artifacts/manifest.json` containing a digest of the harness files that produced `artifacts/`. **Do not modify `agent.py`, `solver_tools.py`, `harness.py`, or `serve.py` after running `eval/run.py`**—Stage 2 re-runs a random dev sample live and rejects mismatched or hard-coded outputs.
   - If you generated `artifacts/` using a local model (`gemma-4`) or personal API key, you may switch `model_api` in `submission.yaml` to your target `google-cloud/<id>` before committing, provided you document your local model and `JUDGE_MODEL` in `WRITEUP.md`.

3. **Run the 29 Public Dev Tasks & Verify:**

```bash
export HF_TOKEN="<your-huggingface-read-token>"

# 1. Run all 29 dev tasks (caches tasks in ~/.cache/plebench/tasks/ and exports ../GooglePLE/artifacts/)
uv run python eval/run.py ../GooglePLE

# 2. Verify artifact rules (<= 512 MiB, <= 10,000 files, no symlinks/Git LFS) and re-grade offline
uv run python -m kit artifacts ../GooglePLE
uv run python eval/run.py --artifacts ../GooglePLE

# 3. Commit harness + submission.yaml + artifacts/ together, then run final kit check
git -C ../GooglePLE add -A
git -C ../GooglePLE commit -m "PLE harness submission"
uv run python -m kit check ../GooglePLE
git -C ../GooglePLE push
git -C ../GooglePLE rev-parse HEAD
```

Push to a **personal** GitHub repository (organization repos are rejected), copy the 40-character `git rev-parse HEAD` SHA and your 3 figures into `WRITEUP.md`, and submit on Kaggle.

#### Pre-Submission Checklist

1. Run `uv run python -m kit check ../GooglePLE` to verify `submission.yaml`, `serve.py`, and `harness.py`.
2. Run `uv run python eval/run.py ../GooglePLE` across at least 2 models (e.g., local `gemma-4` + a second model family) to generate `artifacts/`, then run `uv run python -m kit artifacts ../GooglePLE`.
3. Add your 3 required figures (`figures/architecture_diagram.png`, `figures/score_vs_cost.png`, `figures/failure_breakdown.png`) and replace the bracketed placeholders in `WRITEUP.md` with your actual dev scores, commit SHA, and GitHub repo URL.

### Execution Flow

On startup, `agent.py` auto-loads plugins from `custom_tools/*.py`, applies persisted rules from `.agent_state/evolution_state.json`, and registers project `_SKIP_DIRS` on `developer_tools`. During execution:

1. **`init_run` -> Parallel Specialists:** `init_run` records `original_prompt` and `run_id`, then dispatches the raw prompt directly to `developer_parallel_step` and `solver_parallel_step` concurrently (zero upfront manager framing), joining at `parallel_join`.
2. **Quality Review (`manager_review_step`):** `managerAgent` (without `AgentTool`) inspects specialist outputs, `notes.md`, and telemetry against `original_prompt`, ending with `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.
3. **Evaluation & Targeted Follow-Up (`collaboration_evaluator` -> `collaboration_router`):** Loops up to `_MAX_COLLAB_ROUNDS` (default `6`, via `PLE_MAX_COLLAB_ROUNDS`) when concrete gaps remain, defaulting to `"done"` if no explicit route JSON is present.
4. **Self-Healing Retry (`evolution_step`):** If any step fails or returns `"status": "error"`, `evolution_step` (up to `_MAX_EVOLUTION_PASSES`, default `2`) runs `developerAgent` to inspect telemetry, build missing custom tools, or add behavioral rules, then routes `"retry"` back through `collaboration_router` before `finalize_output` clears the run checkpoint.

---

## 3. Monitor

### Agent & Tool Telemetry

Every tool call across all agents is intercepted by `telemetry_after_tool_callback` (`agent_evolution.py`), and workflow step outcomes are logged via `record_agent_outcome`.

- **Telemetry log:** `.agent_state/agent_telemetry.jsonl` (JSON Lines with `timestamp`, `event_type`, `agent`, `target`, `status`, `error`, `details`).
- **Evolved rules & history:** `.agent_state/evolution_state.json`.
- **Workflow checkpoints:** `.agent_state/workflow_checkpoints.json` (keyed by 16-char SHA-256 `run_id` and `r<round>:<step_name>`).
- **Shell & background job logs:** `.agent_state/last_shell.log` and `.agent_state/jobs/<job_id>.log`.
- **Agent work notes:** `notes/<agent_name>/notes.md`.
- **Developer error log:** `developer_tools.track_error()` -> `error_tracking.jsonl`.

Quick CLI inspection:

```bash
# Watch live telemetry events
tail -f .agent_state/agent_telemetry.jsonl

# Filter errors only
grep '"status": "error"' .agent_state/agent_telemetry.jsonl

# Check active evolved rules
cat .agent_state/evolution_state.json
```

Inside the agent team, `developerAgent` and `managerAgent` can call `inspect_agent_telemetry(agent_name, status_filter, limit)` and `get_evolution_status(agent_name)` directly.

---

## 4. Troubleshoot

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `ImportError: cannot import name '_ExtendedAttributes' from 'opentelemetry.util.types'` | `adk` resolved to `/opt/anaconda3/bin/adk` (Anaconda `base`) instead of `.venv`. | Run `conda deactivate`, install ADK in `.venv`, and launch with `.venv/bin/adk web --port 8005`. |
| `ImportError: LiteLLM support requires: pip install google-adk[extensions]` | Missing `extensions` extra in `.venv` (or unquoted `[extensions]` failed in zsh). | Run `.venv/bin/pip install "google-adk[extensions]"`. |
| `Model not found` from `llama-server` | `llama-server` uses `--alias "gemma-4"`, while `GEM_DEV_ADK_MODEL` defaults to `openai/gemma4-local`. | Export `GEM_DEV_ADK_MODEL="openai/gemma-4"` to match `--alias`. |
| `Read-only file system` in container | `/opt/harness` is read-only in PLE Stage 2. | `agent.py` automatically falls back to `/tmp/agi_agent_state` if `BASE_PATH/.agent_state` is not writable. |
| `ModuleNotFoundError: No module named 'microflow_observers'` | Older `agent.py` had unused `microflow_*` imports. | Use the updated `agent.py` (which removes them). |
| LLM connection refused / timeout | Local model server is not running on `127.0.0.1:8080/v1`. | Start `llama-server` or update `GEM_DEV_ADK_API_BASE` / `MODEL_BASE_URL`. |
| `Access denied: path '...' is outside base path` | `developer_tools.py` blocks path traversal outside `base_path_str`. | Set `BASE_PATH` to the project root, or pass `--workspace` to `harness.py`. |
| Stale or stuck workflow state after a crash | Incomplete run left in `.agent_state/workflow_checkpoints.json`. | Delete the specific `run_id` entry or remove `.agent_state/workflow_checkpoints.json`. |
| Bad behavioral rule causing loops or regressions | An overly broad rule added via `evolve_agent_behavior`. | Have `developerAgent` call `rollback_agent_behavior(agent_name, steps=1)` or edit `.agent_state/evolution_state.json`. |

---

## 5. Improve

### Runtime Self-Evolution (No Code Changes Required)

- **Add Python plugins:** Place `.py` files in `custom_tools/` and call `register_tool(module_name, function_name, target_agents=["all"])` (or restart to auto-load via `load_custom_tools_directory`).
- **Wrap CLI/non-Python tools:** Use `register_command_tool(tool_name, command, description, target_agents)` to wrap Bash, Node.js, Go, Rust, or Swift binaries into `custom_tools/<tool_name>.py`.
- **Refine agent prompts safely:** Use `evolve_agent_behavior(agent_name, behavior_rule, reason)` to append persistent `[EVOLVED BEHAVIORAL RULES]` without touching the base model weights, and `rollback_agent_behavior` to revert.

### Codebase Improvements to Consider

1. **Add unit & integration tests:** Add `pytest` suites for `tool_validation.coerce_tool_arguments`, `solver_tools` unit conversions/IFC clash checks, `agent_evolution` persistence/rollback, and mocked `Workflow` routing.
2. **Harden `developer_tools.py` command & script helpers:** Replace `shell=True` in `run_shell_command` / `register_command_tool` where feasible, and migrate temp `.py` helper scripts to `tempfile`.
3. **Rotate telemetry and checkpoint files:** Add size-based rotation for `.agent_state/agent_telemetry.jsonl` and TTL pruning for abandoned entries in `.agent_state/workflow_checkpoints.json`.

---

## 6. PLE Competition Evaluation & Submission Guide

### Official Links
- Competition: `https://www.kaggle.com/competitions/physical-engineerings-last-exam`
- Guide & Rules: `https://ple-bench.com/competition/guide`
- Kit & Template: `https://github.com/google-research/ple` and `https://github.com/physical-engineerings-last-exam/submission-template`

### Stage 1: Writeup Qualification Gate (100 Points, Top 100 Advance)
Your entry must pass `uv run python -m kit check` and `uv run python -m kit artifacts` before being scored on the 100-point Stage 1 Writeup Rubric (<= 2,000 words, written for an ML researcher):

| Criterion | Points | What Judges Look For |
| :--- | :--- | :--- |
| **Insight & Failure Analysis** | 25 | Real dev-set failures (misread callouts, wrong code clauses, unit errors, early stopping), controlled ablations, and failed ideas. |
| **Engineering Reasoning** | 25 | Concrete dev-task walkthrough comparing agent trajectory vs. a licensed engineer (CAD/PDF reading, code tables, solvers). |
| **Cross-Model Generalizability** | 15 | 29 dev-task comparison across >= 2 models (ideally different families) in a Writeup table; commit one target `google-cloud/<id>` in `submission.yaml`. |
| **Efficiency & Scaling** | 20 | Dev score vs. compute budget (calls, tokens, runtime, parallel attempts), marking accuracy plateau and headroom. |
| **Clarity & Visuals** | 15 | Headline finding near the top, <= 2,000 words, and 3 required figures: (1) architecture diagram, (2) score-vs-cost plot, (3) dev-set failure breakdown. |

### Stage 2: Hidden Test Evaluation (56 Tasks x 3 Runs = 168 Runs)
Top 100 finalists are evaluated across **56 hidden test tasks** (6 Structural, 9 Civil, 18 Electrical, 23 Mechanical):
1. **Build & Smoke Test:** Clones your commit, runs `install` once in `debian:bookworm` (30-min timeout, `/opt/harness` <= 2 GiB compressed), and verifies `serve` binds `0.0.0.0:$PORT` within 120s, writes a test file, and sends `done`.
2. **Reproducibility Check:** Grades committed `artifacts/` on the 29 public dev tasks and re-runs a random dev sample live.
3. **Isolated Execution:** Each task runs in a container with **2 CPUs, 4 GB RAM, read-only `/opt/harness`, writable 1 GB `/tmp` and `$HOME`, and a 6-hour limit** over WebSocket. Verification scripts check quantitative/CAD/IFC constraints while `Claude Opus 5.5` grades open-ended deliverables (`0.0`–`1.0`; unrecovered crashes/timeouts score `0.0`).
4. **Proxy & Prize Ranking:** Stage 2 blocks custom `.env` API keys, external model servers, and web search; Google injects sponsored credentials via `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` / `GOOGLE_GEMINI_BASE_URL`. Finalists must achieve a **mean score >= 0.138** to qualify for the performance-cost Pareto frontier; the top 3 systems on the frontier (ranked by mean score) win prizes.

### Sponsored Models (`model_api` in `submission.yaml`)

| `model_api` Identifier | Model Name | Family |
| :--- | :--- | :--- |
| `google-cloud/gemini-4-carbon` | Gemini 4 Carbon | Gemini |
| `google-cloud/gemini-4-neon` | Gemini 4 Neon | Gemini |
| `google-cloud/gemini-4-hydrogen` | Gemini 4 Hydrogen | Gemini |
| `google-cloud/gemini-4-argon` | Gemini 4 Argon | Gemini |
| `google-cloud/gemini-3.8-flash` | Gemini 3.8 Flash | Gemini |
| `google-cloud/gemini-3.1-pro-preview` | Gemini 3.1 Pro (Preview) | Gemini |
| `google-cloud/gemma-4-26b` | Gemma 4 26B A4B | Gemma (Open-Weight) |
| `google-cloud/claude-opus-5-5` | Claude Opus 5.5 | Claude |
| `google-cloud/gpt-oss-120b` | gpt-oss 120B | Open-Weight |
| `google-cloud/glm-5.2` | GLM 5.2 | GLM (Open-Weight) |
| `google-cloud/llama-4-maverick` | Llama 4 Maverick 17B 128E | Llama (Open-Weight) |

### Submission Steps
1. **Clone the official PLE kit** (`google-research/ple`) alongside this repository:
   ```bash
   git clone https://github.com/google-research/ple.git
   cd ple
   ```
2. **Validate the harness, generate dev artifacts, and verify `artifacts/`:**
   Before running live Docker/smoke/MCP checks locally with a `google-cloud/*` model in `submission.yaml`, export `MODEL_PROXY_URL` and `MODEL_PROXY_KEY` (or pass `--env-file <path>`):
   ```bash
   export MODEL_PROXY_URL="http://127.0.0.1:8080/v1"
   export MODEL_PROXY_KEY="local"
   uv run python -m kit check ../GooglePLE        # or: uv run python -m kit check ../GooglePLE --env-file .env
   uv run python eval/run.py ../GooglePLE
   uv run python -m kit artifacts ../GooglePLE
   ```
   *(Ensure `artifacts/` is an unpacked directory <= 512 MiB and <= 10,000 files with no Git LFS or symlinks, test across >= 2 models, generate the 3 required figures via `python figures/generate_figures.py`, and document your local model and judge setup in `WRITEUP.md`.)*
3. **Commit and push in one commit** (code, `submission.yaml`, `serve.py`/`harness.py`, Apache-2.0/MIT `LICENSE`, and unpacked `artifacts/`):
   ```bash
   git add -A && git commit -m "PLE harness submission"
   git push origin main
   git rev-parse HEAD   # copy the 40-character commit SHA
   ```
   *(If your repo is private during the competition, install the `ple-submission` GitHub App and make the repo public at competition close.)*
4. **Submit via Kaggle Writeups:**
   - Open the competition **Writeups** tab on Kaggle and click **New Writeup**.
   - Attach your GitHub repository URL under **Project Links**, paste your **40-character commit SHA** at the top of the Writeup, and click **Submit**.
   - *Note: Direct registration/submission on `ple-bench.com` is closed; all official entries must be submitted via Kaggle Writeups.*
