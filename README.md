# GooglePLE: Self-Evolving Multi-Agent Harness (`autonomous_agent_team`)

An autonomous, self-evolving multi-agent harness built on **Google ADK Python v2.0.0** (`google.adk`) and **LiteLLM** for **Physical-Engineering's Last Exam (PLE)**. It pairs parallel specialist agents (`solverAgent` and `developerAgent`) with an evidence-gated Goal & Impact Reviewer (`managerAgent`), strict tool argument coercion, live telemetry, and runtime tool/behavior evolution.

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
| `WRITEUP.md` & `figures/` | Kaggle Stage 1 Writeup (`<= 2,000` words) and 3 required figures (`architecture_diagram.png`, `score_vs_cost.png`, `failure_breakdown.png`). |

---

## 1. Install

### Prerequisites

- **Python 3.10+** (`3.12` recommended)
- **LLM backend:** Google AI Studio (`GEMINI_API_KEY`), another OpenAI/Anthropic/Gemini endpoint, or a local `llama.cpp` `llama-server`
- **For PLE Validation & Dev Evaluation only:** `uv`, **Docker** (~15 GB free disk), and a Hugging Face `HF_TOKEN` with access to `google/physical-engineerings-last-exam`

### Python Virtual Environment

Deactivate Anaconda `base` first so `adk` and `pip` resolve inside `.venv`:

```bash
conda deactivate 2>/dev/null || true
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BASE_PATH` | `cwd` | Root workspace for files, `.agent_state/`, `custom_tools/`, and `notes/`. |
| `GEM_DEV_ADK_MODEL` | `openai/gemma4-local` | LiteLLM model ID (e.g., `openai/gemini-3.5-flash-lite` or `openai/gemma-4`). |
| `GEM_DEV_ADK_API_BASE` | `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` / `ANTHROPIC_BASE_URL` / `http://127.0.0.1:8080/v1` | OpenAI-compatible or Stage 2 proxy inference endpoint URL. |
| `GEM_DEV_ADK_API_KEY` | `OPENAI_API_KEY` / `MODEL_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` / `local` | API key passed to `LiteLlm`. |
| `GEM_DEV_PARALLEL_CANDIDATES` | `3` | Parallel attempts per specialist round (set `1` on Free Tier 5-RPM APIs or single-slot local servers). |
| `PLE_MODEL_API` | *(unset)* | Sponsored `google-cloud/<id>` override passed to `harness.py` / `serve.py`. |
| `PLE_MAX_COLLAB_ROUNDS` | `6` | Maximum specialist + reviewer rounds per task. |
| `PLE_MAX_EVOLUTION_PASSES` | `2` | Maximum `evolution_step` self-healing passes per task. |
| `HF_TOKEN` | *(unset)* | Hugging Face read token for the gated PLE dev dataset. |
| `PORT` | `8080` | Port for `serve.py` WebSocket server. |

---

## 2. Run Locally (No Docker Required)

Choose **Option A** (Google AI Studio) or **Option B** (local `llama-server`), then launch with `harness.py`, `adk web`, or `adk run`.

### Option A — Google AI Studio

List available models on your key first (`curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY" | grep -E '"name":'`), then export:

```bash
export BASE_PATH="$(pwd)"
export GEMINI_API_KEY="<your-ai-studio-api-key>"
export GEM_DEV_ADK_API_KEY="$GEMINI_API_KEY"
export GEM_DEV_ADK_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
export GEM_DEV_ADK_MODEL="openai/gemini-3.5-flash-lite"
export GEM_DEV_PARALLEL_CANDIDATES=1
```

> **Free Tier RPM note:** AI Studio Free Tier limits `gemini-3.5-flash` to 5 RPM. Keep `GEM_DEV_PARALLEL_CANDIDATES=1` (or use `gemini-3.5-flash-lite`) during local Free Tier runs; Stage 2 uses `3` without the 5-RPM limit.

### Option B — Local `llama-server` (`127.0.0.1:8080`)

Start `llama-server`:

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

Export the local endpoint (check `curl -s http://127.0.0.1:8080/v1/models` to confirm the model ID):

```bash
export BASE_PATH="$(pwd)"
export GEM_DEV_ADK_API_BASE="http://127.0.0.1:8080/v1"
export GEM_DEV_ADK_API_KEY="local"
export GEM_DEV_ADK_MODEL="openai/gemma-4"
export GEM_DEV_PARALLEL_CANDIDATES=1
```

### Launch

```bash
python harness.py \
  --workspace "$(pwd)" \
  --prompt "Verify unit conversion and inspect the workspace."
```

Or use ADK's interactive UI / CLI:

```bash
.venv/bin/adk web --port 8005
.venv/bin/adk run .
```

### Execution Flow

1. **`init_run` -> Parallel Specialists:** Records `original_prompt` and `run_id`, then dispatches directly to `developer_parallel_step` and `solver_parallel_step` (each inspects the workspace and `notes.md` before creating files or mocks), joining at `parallel_join`.
2. **Evidence-Gated Review (`manager_review_step`):** `managerAgent` verifies concrete passing execution/test `EVIDENCE` before returning `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.
3. **Context-Preserving Follow-Up (`collaboration_evaluator` -> `collaboration_router`):** Carries forward prior-round summaries and `notes.md` references up to `_MAX_COLLAB_ROUNDS` (`6`).
4. **Self-Healing Retry (`evolution_step`):** Inspects `.agent_state/agent_telemetry.jsonl`, builds missing `custom_tools/`, or appends behavioral rules via `evolve_agent_behavior`, then retries through `collaboration_router`.

---

## 3. Validate & Evaluate (`../ple`, Docker Required)

Keep `google-research/ple` as a **sibling directory** (`../ple`, outside `GooglePLE/`) so kit/task files never bloat your submission repo.

### Step 1 — Install `uv` and Clone `ple`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

cd ..
git clone https://github.com/google-research/ple.git
cd ple
uv sync
```

### Step 2 — Ensure Docker & `HF_TOKEN` Are Ready

1. **Docker:** Start Docker Desktop (`open -a Docker`) and verify `docker info` succeeds (~15 GB free disk needed). *On macOS 12 (Intel), avoid compiling `colima`/`qemu` via `brew install`—use a prebuilt Docker Desktop `.dmg` or run `../ple` on a Linux VM.*
2. **Hugging Face Token:** Request access at `https://huggingface.co/datasets/google/physical-engineerings-last-exam`, create a Read token at `https://huggingface.co/settings/tokens`, and export it:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```

### Step 3 — Run `kit check`, `eval/run.py`, and `kit artifacts`

From `../ple`:

```bash
export MODEL_PROXY_URL="http://127.0.0.1:8080/v1"
export MODEL_PROXY_KEY="local"

uv run python -m kit check ../GooglePLE
uv run python eval/run.py ../GooglePLE
uv run python -m kit artifacts ../GooglePLE
```

> **Reproducibility rule:** `eval/run.py` records a digest of your harness in `artifacts/manifest.json`. Do **not** edit `agent.py`, `solver_tools.py`, `harness.py`, or `serve.py` after running `eval/run.py`.

---

## 4. Submit (GitHub + Kaggle Writeups)

### Stage 1 & Stage 2 Requirements Summary
* **Stage 1 Writeup (100 pts, Top 100 advance):** `<= 2,000` words covering Insight & Failure Analysis (25), Engineering Reasoning (25), Cross-Model Generalizability across `>= 2` models (15), Efficiency & Scaling (20), and Clarity & 3 Figures (15).
* **Stage 2 Hidden Set (56 tasks x 3 runs = 168 runs):** Runs in isolated containers (`debian:bookworm`, 2 CPUs, 4 GB RAM, read-only `/opt/harness`, 6h/task limit) with Google's sponsored proxy (custom `.env` keys and web search blocked). Mean score `>= 0.138` qualifies for the performance-cost Pareto frontier; top 3 frontier systems ranked by mean score win prizes.
* **Target `model_api` in `submission.yaml`:** Currently set to `google-cloud/gemini-3.8-flash` (sponsored options also include `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.1-pro-preview`, `gemma-4-26b`, `claude-opus-5-5`, `gpt-oss-120b`, `glm-5.2`, `llama-4-maverick`).

### Submission Commands

1. Update `figures/` (`python figures/generate_figures.py`) and replace the bracketed placeholders in `WRITEUP.md` with your actual dev scores, cross-model table, and local model/judge setup.
2. Verify `artifacts/` is unpacked (`<= 512 MiB`, `<= 10,000` files, no Git LFS or symlinks) and no `.env` or API keys are tracked.
3. Commit everything together, run a final `kit check`, and push to a **personal** GitHub repo:
   ```bash
   git -C ../GooglePLE add -A
   git -C ../GooglePLE commit -m "PLE harness submission"
   uv run python -m kit check ../GooglePLE
   git -C ../GooglePLE push origin main
   git -C ../GooglePLE rev-parse HEAD
   ```
   *(If private during the competition, install the `ple-submission` GitHub App and make the repo public at competition close.)*
4. On Kaggle, open **Writeups -> New Writeup**, attach your GitHub repository URL under **Project Links**, paste the 40-character `git rev-parse HEAD` SHA at the top, and click **Submit**. *(Direct submission on `ple-bench.com` is closed.)*

---

## 5. Monitor & Troubleshoot

### Telemetry & Logs
```bash
tail -f .agent_state/agent_telemetry.jsonl
grep '"status": "error"' .agent_state/agent_telemetry.jsonl
cat .agent_state/evolution_state.json
```

### Common Fixes

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `No module named 'mcp'` / `acompletion_with_mcp` | `litellm` missing `mcp` dependency. | `.venv/bin/pip install --upgrade mcp litellm` (included in `requirements.txt`). |
| `404 models/... is not found` (AI Studio) | Model name not enabled on that key. | Query `/v1beta/models?key=$GEMINI_API_KEY` and set `GEM_DEV_ADK_MODEL="openai/<id>"`. |
| `429 RESOURCE_EXHAUSTED` (5 RPM Free Tier) | 6 concurrent workers exceed Free Tier RPM. | Export `GEM_DEV_PARALLEL_CANDIDATES=1` and use `openai/gemini-3.5-flash-lite`. |
| `Cannot connect to the Docker daemon` | Docker not running. | Start Docker Desktop or run `../ple` on a Linux VM with Docker. |
| `No space left on device` on macOS 12 `brew` | Homebrew compiling Go/QEMU from source. | `brew cleanup --prune=all && rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew`; avoid `brew` Docker builds on macOS 12. |
| `GatedRepoError` from Hugging Face | Access not granted or `HF_TOKEN` unset. | Request access on the dataset page and `export HF_TOKEN="hf_..."`. |
| `zsh: command not found: #` | Interactive `zsh` rejects inline `#` comments. | Paste commands without inline `#` comments. |
| `[WARN] files: not committed: notes/...` | Local `harness.py` run created `notes/`. | Keep `notes/`, `workspace/`, and `attempts/` in `.gitignore`. |
