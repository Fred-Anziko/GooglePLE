# GooglePLE: Complete Setup, Docker, Evaluation & Submission Guide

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

## Step 1: Prerequisites & Disk Space

* **Python 3.10+** (`3.12` recommended) and **Git**
* **Disk space:** At least **15–20 GB free** (`df -h /`) if running PLE Docker evaluations locally
* **LLM backend:** Google AI Studio (`GEMINI_API_KEY`), another OpenAI/Anthropic/Gemini endpoint, or a local `llama.cpp` `llama-server`
* **Hugging Face account:** Required to download the gated 29-task PLE dev dataset

---

## Step 2: Install Python Environment (`.venv`)

From inside `GooglePLE/`, deactivate Anaconda `base` first so `adk` and `pip` resolve inside `.venv`:

```bash
conda deactivate 2>/dev/null || true
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Key Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BASE_PATH` | `cwd` | Root workspace for files, `.agent_state/`, `custom_tools/`, and `notes/`. |
| `GEM_DEV_ADK_MODEL` | `openai/gemma4-local` | LiteLLM model ID (e.g., `openai/gemini-3.5-flash-lite` or `openai/gemma-4`). |
| `GEM_DEV_ADK_API_BASE` | `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` / `ANTHROPIC_BASE_URL` / `http://127.0.0.1:8080/v1` | Inference endpoint URL. |
| `GEM_DEV_ADK_API_KEY` | `OPENAI_API_KEY` / `MODEL_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` / `local` | API key passed to `LiteLlm`. |
| `GEM_DEV_PARALLEL_CANDIDATES` | `3` | Parallel attempts per specialist round (set `1` on Free Tier 5-RPM APIs or single-slot local servers). |
| `PLE_MODEL_API` | *(unset)* | Sponsored `google-cloud/<id>` override passed to `harness.py` / `serve.py`. |
| `PLE_MAX_COLLAB_ROUNDS` | `6` | Maximum specialist + reviewer rounds per task. |
| `PLE_MAX_EVOLUTION_PASSES` | `2` | Maximum `evolution_step` self-healing passes per task. |
| `HF_TOKEN` | *(unset)* | Hugging Face read token for the gated PLE dev dataset. |
| `PORT` | `8080` | Port for `serve.py` WebSocket server. |

---

## Step 3: Run Locally (No Docker Required)

Use this step to test `GooglePLE` directly on your machine before running Docker evaluations.

### Option A — Google AI Studio

List available model IDs on your key first:

```bash
curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY" | grep -E '"name":'
```

Export your key and model (without inline `#` comments in `zsh`):

```bash
export BASE_PATH="$(pwd)"
export GEMINI_API_KEY="<your-ai-studio-api-key>"
export GEM_DEV_ADK_API_KEY="$GEMINI_API_KEY"
export GEM_DEV_ADK_API_BASE="https://generativelanguage.googleapis.com/v1beta/openai/"
export GEM_DEV_ADK_MODEL="openai/gemini-3.5-flash-lite"
export GEM_DEV_PARALLEL_CANDIDATES=1
```

> **Free Tier RPM limit:** AI Studio Free Tier caps `gemini-3.5-flash` at 5 RPM. Keep `GEM_DEV_PARALLEL_CANDIDATES=1` (or use `openai/gemini-3.5-flash-lite`) locally; Stage 2 uses `3` without the 5-RPM cap.

### Option B — Local `llama-server` (`127.0.0.1:8080`)

Start `llama-server` in a separate terminal *(if `dyld` reports `@rpath/libllama-server-impl.dylib` not found after moving `llama.cpp`, run `install_name_tool -add_rpath "$(pwd)/llama.cpp/build/bin" ./llama.cpp/build/bin/llama-server` once)*:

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

Check `curl -s http://127.0.0.1:8080/v1/models`, then export:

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

Or launch the ADK Web UI / CLI:

```bash
.venv/bin/adk web --port 8005
.venv/bin/adk run .
```

### Execution Flow

1. **`init_run` -> Parallel Specialists:** Records `original_prompt` and `run_id`, then dispatches to `developer_parallel_step` and `solver_parallel_step` (each inspects the workspace and `notes.md` before creating files or mocks), joining at `parallel_join`.
2. **Evidence-Gated Review (`manager_review_step`):** `managerAgent` verifies concrete passing execution/test `EVIDENCE` before returning `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.
3. **Context-Preserving Follow-Up (`collaboration_evaluator` -> `collaboration_router`):** Carries forward prior-round summaries and `notes.md` references up to `_MAX_COLLAB_ROUNDS` (`6`).
4. **Self-Healing Retry (`evolution_step`):** Inspects `.agent_state/agent_telemetry.jsonl`, builds missing `custom_tools/`, or appends behavioral rules via `evolve_agent_behavior`, then retries through `collaboration_router`.

---

## Step 4: Install Docker & Understand PLE Docker Images

`kit check` and `eval/run.py` require a running **Docker daemon**. You do **not** manually `docker pull` images beforehand—the `ple` kit builds them automatically:
1. **Builder & Harness Image (`kit check`):** Builds a `debian:bookworm` container, runs `install:` from `submission.yaml` into `/opt/harness/venv`, launches `serve.py` on `0.0.0.0:$PORT`, and runs a 120s smoke test.
2. **Task & Verifier Images (`eval/run.py`):** Downloads the 29 dev tasks (`~/.cache/plebench/tasks/`), builds task-specific verifier images (required for 17 of the 29 dev tasks), runs `GooglePLE` inside isolated containers (`2 CPUs, 4 GB RAM, read-only /opt/harness`), and exports `../GooglePLE/artifacts/`.

### Install Docker by Platform

#### Linux (Ubuntu / Debian — Recommended for `eval/run.py`)
```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-buildx-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker
docker info
```

#### macOS 13+ (Apple Silicon or Intel)
Download and install **Docker Desktop** from `https://www.docker.com/products/docker-desktop/` (or `brew install --cask docker`), launch it, and verify:
```bash
open -a Docker
docker info
```

#### macOS 12 (Intel)
Do **not** run `brew install colima` or `brew install docker` on macOS 12—Homebrew has no prebuilt bottles for macOS 12 and compiles Go/QEMU from source, which can fill disk space. Instead, install **Docker Desktop 4.24.0 (Intel)** (last major series supporting macOS 12 Monterey) or run Steps 5–6 on a Linux VM with `>= 20 GB` free disk:
```bash
curl -L -o ~/Downloads/Docker-4.24.0.dmg https://desktop.docker.com/mac/main/amd64/122432/Docker.dmg
hdiutil attach ~/Downloads/Docker-4.24.0.dmg
rm -rf /Applications/Docker.app
cp -R "/Volumes/Docker/Docker.app" /Applications/
hdiutil detach "/Volumes/Docker"
rm -f ~/Downloads/Docker-4.24.0.dmg
open -a Docker
```
*(Disable "Automatically check for updates" in Docker Desktop Settings so it stays on the macOS 12-compatible version.)*

### Clean Local Disk (If Needed)
```bash
df -h /
brew cleanup --prune=all
rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew
docker system prune -af
```

---

## Step 5: Install `uv`, Clone `../ple`, Validate & Run Dev Evaluation

Keep `google-research/ple` as a **sibling directory** (`../ple`, outside `GooglePLE/`) so kit/task files never bloat your submission repo.

### 5.1 Install `uv` and Clone `ple`
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"

cd ..
git clone https://github.com/google-research/ple.git
cd ple
uv sync
```

### 5.2 Grant Hugging Face Access & Export `HF_TOKEN`
1. Sign in to Hugging Face and request access at `https://huggingface.co/datasets/google/physical-engineerings-last-exam`.
2. Create a **Read** token at `https://huggingface.co/settings/tokens`.
3. Export `HF_TOKEN` and verify access:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   uv run python -c "import os; from huggingface_hub import HfApi; print(HfApi(token=os.environ['HF_TOKEN']).dataset_info('google/physical-engineerings-last-exam').id)"
   ```

### 5.3 Commit `GooglePLE` & Run `kit check`, `eval/run.py`, and `kit artifacts`
Ensure `GooglePLE` changes are committed first (`kit check` builds from your git commit):

```bash
git -C ../GooglePLE add -A
git -C ../GooglePLE commit -m "Prepare GooglePLE harness"

export MODEL_PROXY_URL="http://host.docker.internal:8080/v1"
export MODEL_PROXY_KEY="local"

uv run python -m kit check ../GooglePLE
uv run python eval/run.py ../GooglePLE
uv run python -m kit artifacts ../GooglePLE
uv run python eval/run.py --artifacts ../GooglePLE
```

> **Notes:**
> * If using AI Studio instead of `llama-server`, set `MODEL_PROXY_URL="https://generativelanguage.googleapis.com/v1beta/openai/"` and `MODEL_PROXY_KEY="$GEMINI_API_KEY"`.
> * For the 17 judge-graded dev tasks (`14` rubric + `3` checks-judge), also export `JUDGE_BASE_URL`, `JUDGE_API_KEY`, and `JUDGE_MODEL` (or check `uv run python eval/run.py --help`).
> * **Reproducibility rule:** `eval/run.py` writes a harness digest into `artifacts/manifest.json`. Do **not** modify `agent.py`, `solver_tools.py`, `harness.py`, or `serve.py` after running `eval/run.py`.

---

## Step 6: Prepare Writeup & Submit (GitHub + Kaggle)

### Stage 1 & Stage 2 Rules Summary
* **Timeline:** Final Submission Deadline **Jan 5, 2027 (11:59 PM UTC / Jan 6, 2027 2:59 AM GMT+3)**; Stage 1 judging complete **Jan 19, 2027** (Top 100 advance); Stage 2 results & winners **Jan 26, 2027**.
* **Stage 1 Writeup (100 pts, Top 100 advance):** `<= 2,000` words, a **Media Gallery cover image**, and **3 required figures** covering Insight & Failure Analysis (25), Engineering Reasoning (25), Cross-Model Generalizability across `>= 2` models (15), Efficiency & Scaling (20), and Clarity & Visuals (15). You can un-submit, edit, and re-submit until the deadline; un-submitted drafts are not judged.
* **Stage 2 Hidden Set (56 tasks x 3 runs = 168 runs):** Runs in isolated containers (`debian:bookworm`, 2 CPUs, 4 GB RAM, read-only `/opt/harness`, 6h/task limit) with Google's sponsored proxy (custom `.env` keys and web search blocked). Mean score `>= 0.138` qualifies for the performance-cost Pareto frontier; top 3 frontier systems ranked by mean score win prizes.
* **Target `model_api` in `submission.yaml`:** Currently `google-cloud/gemini-3.8-flash` (other sponsored IDs: `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.1-pro-preview`, `gemma-4-26b`, `claude-opus-5-5`, `gpt-oss-120b`, `glm-5.2`, `llama-4-maverick`).

### Collecting Benchmark Data for `WRITEUP.md` & `figures/`

1. **Extract dev scores, costs, and failures:** After `uv run python eval/run.py ../GooglePLE` completes, read `../GooglePLE/artifacts/results.json` (plus per-task verifier logs and `.agent_state/agent_telemetry.jsonl`) for your mean dev score, per-task `0.0`–`1.0` rewards, token/cost totals, failure categories, and Engineering Reasoning walkthrough.
2. **Run a 2+ model comparison (Criterion 3):** Run `eval/run.py` once with local `llama-server` (`gemma-4`) and once with Google AI Studio (`gemini-3.5-flash-lite` or `gemma-4-26b-a4b-it`), copying each `artifacts/results.json` to a separate backup (outside `GooglePLE/`) before the next run overwrites `artifacts/`.
3. **Run scaling/ablation checks (Criteria 1 & 4):** Compare `GEM_DEV_PARALLEL_CANDIDATES=1` vs `3` (or `PLE_MAX_COLLAB_ROUNDS=1, 3, 6`) to plot dev score vs. compute budget.
4. **Update figures & writeup:** Feed your measured numbers into `figures/generate_figures.py` (`python figures/generate_figures.py`) and replace all bracketed placeholders in `WRITEUP.md`.

### Submission Steps
1. Generate your 3 figures (`python figures/generate_figures.py` inside `GooglePLE/`) and replace the bracketed placeholders in `WRITEUP.md` with your actual dev scores, cross-model comparison table, and local model/judge setup.
2. Verify `artifacts/` is unpacked (`<= 512 MiB`, `<= 10,000` files, no Git LFS or symlinks) and no `.env` or API keys are tracked.
3. Commit everything together, run a final `kit check`, and push to a **personal** GitHub repository:
   ```bash
   git -C ../GooglePLE add -A
   git -C ../GooglePLE commit -m "PLE harness submission"
   uv run python -m kit check ../GooglePLE
   git -C ../GooglePLE push origin main
   git -C ../GooglePLE rev-parse HEAD
   ```
   *(If your repo is private during the competition, install the `ple-submission` GitHub App and make the repo public at competition close.)*
4. On Kaggle (`https://www.kaggle.com/competitions/physical-engineerings-last-exam`), open **Writeups -> New Writeup**, upload a **Media Gallery cover image** plus your 3 figures, attach your GitHub repository URL under **Project Links**, paste the 40-character `git rev-parse HEAD` SHA at the top, document your local model and `JUDGE_MODEL` (if custom), and click **Submit**. *(Un-submitted drafts are not judged; direct submission on `ple-bench.com` is closed.)*

### Citation
```bibtex
@misc{han2026ple,
  title         = {{PLE}: Physical-Engineering's Last Exam},
  author        = {Rujun Han and Yufan Zhuang and Arijit Ray and Han Yu and Zhongying CuiZhu and George Lee and Yifei Ming and Binz Roy and Varun Sakalkar and Vishy Tirumalashetty and Burak Gokturk and Tomas Pfister and Chen-Yu Lee},
  year          = {2026},
  eprint        = {2610.30537},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2610.30537}
}
```

---

## Step 7: Monitor & Troubleshoot

### Telemetry & Logs
```bash
tail -f .agent_state/agent_telemetry.jsonl
grep '"status": "error"' .agent_state/agent_telemetry.jsonl
cat .agent_state/evolution_state.json
```

### Common Issues

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `dyld: Library not loaded: @rpath/libllama-server-impl.dylib` | `llama.cpp` was moved after building. | Run `install_name_tool -add_rpath "$(pwd)/llama.cpp/build/bin" ./llama.cpp/build/bin/llama-server`. |
| `No module named 'mcp'` / `acompletion_with_mcp` | `litellm` missing `mcp` dependency. | `.venv/bin/pip install --upgrade mcp litellm` (included in `requirements.txt`). |
| `404 models/... is not found` (AI Studio) | Model name not enabled on that key. | Query `/v1beta/models?key=$GEMINI_API_KEY` and set `GEM_DEV_ADK_MODEL="openai/<id>"`. |
| `429 RESOURCE_EXHAUSTED` (5 RPM Free Tier) | 6 concurrent workers exceed Free Tier RPM. | Export `GEM_DEV_PARALLEL_CANDIDATES=1` and use `openai/gemini-3.5-flash-lite`. |
| `Cannot connect to the Docker daemon` | Docker daemon not running. | Start Docker Desktop / Linux `docker` service before `kit check` or `eval/run.py`. |
| `No space left on device` on macOS 12 `brew` | Homebrew compiling Go/QEMU from source. | `brew cleanup --prune=all && rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew`; avoid `brew` Docker builds on macOS 12. |
| `GatedRepoError` from Hugging Face | Access not granted or `HF_TOKEN` unset. | Request access on the dataset page and `export HF_TOKEN="hf_..."`. |
| `zsh: command not found: #` | Interactive `zsh` rejects inline `#` comments. | Paste commands without inline `#` comments. |
| `[WARN] files: not committed: notes/...` | Local `harness.py` run created `notes/`. | Keep `notes/`, `workspace/`, and `attempts/` in `.gitignore`. |
