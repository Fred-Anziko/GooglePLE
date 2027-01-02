# GooglePLE: Complete Setup, Docker, Evaluation & Submission Guide

An autonomous, self-evolving multi-agent harness built on **Google ADK Python v2.0.0** (`google.adk`) and **LiteLLM** for **Physical-Engineering's Last Exam (PLE)**. It runs `solverAgent` first (`init_run` -> `solver_step`) with `developerAgent` invoked on-demand (peer `AgentTool`, struggle telemetry, or reviewer routing), paired with an evidence-gated Goal & Impact Reviewer (`managerAgent`), strict tool argument coercion, live telemetry, and runtime tool/behavior evolution.

## Architecture Overview

| File | Responsibility | 
| ----- | ----- | 
| `agent.py` | Defines `solverAgent`, `developerAgent` (with peer `AgentTool` links), `managerAgent` (evidence-gated Quality Reviewer with `_verify_claimed_output_files()` hard guard blocking `done` when claimed or requested `output/*` files are missing/empty), `_extract_route_payload()` (`solver` retry fallback on unparseable prose), `custom_tools/` hot-loader, `index_project_manifest()` init, `_run_completion_guard()` pre-exit check, read-only `/opt/harness` state fallback, and the checkpointed ADK `Workflow` (`root_agent` / `app`). | 
| `solver_tools.py` | Physical-engineering tools for `solverAgent`: `index_project_manifest()` (flags revisions/addenda), `pint` unit conversion, Python physics/math execution, PDF drawing/annotation/vector inspection, `.docx` + comment extraction, `.xlsx`/`.csv`, CAD `.dxf`, IFC4 clash checking, and `verify_engineering_deliverable()`. | 
| `developer_tools.py` | Workspace-sandboxed, Git-free file I/O (`_atomic_write_text()` via `mkstemp`/`fsync`/`os.replace`, duplicate-filename guard, `patch_file()`, `undo_last_patch()`, `*_workspace_file` wrappers), shell/background jobs, testing, linting, profiling, system metrics, HTTP, and PostgreSQL tools. | 
| `notes_tools.py` | Thread-safe per-agent Markdown notes under `notes/<agent_name>/notes.md` for cross-agent knowledge sharing. | 
| `agent_evolution.py` | Logs tool/agent telemetry to `.agent_state/agent_telemetry.jsonl` and persists live behavioral rules in `.agent_state/evolution_state.json`. | 
| `tool_validation.py` | Enforces `Annotated`/`Field`/`Literal` constraints, validates `*_json` payloads, coerces LLM type mismatches, and strips unexpected keyword arguments. | 
| `harness.py` | Standalone & PLE runner wrapping `app` via ADK `Runner` and `InMemorySessionService`. | 
| `serve.py` | WebSocket server binding `0.0.0.0:$PORT` for PLE Stage 2 evaluation. | 
| `submission.yaml` | PLE competition config (`model_api: google-cloud/gemini-3.8-flash`, `install`, `serve`). | 
| `WRITEUP.md` & `figures/` | Kaggle Stage 1 Writeup (`<= 2,000` words) and 3 required figures (`architecture_diagram.png`, `score_vs_cost.png`, `failure_breakdown.png`). | 
| `scripts/gcp_eval_and_visualize.sh` | One-command GCP Compute Engine runner for `kit check`, `eval/run.py`, `kit artifacts`, and measured figure generation. | 
| `.devcontainer/devcontainer.json` | GitHub Codespaces environment with Python 3.12, Docker-in-Docker, and `uv`. | 

## Quick Start: Run All 29 Dev Tasks on GitHub Actions (\$0, Automated)

You don't need Docker locally or paid cloud billing (GCP \$300 trial credits issued on or after **November 16, 2026** exclude Gemini API / Vertex AI). Use the **10-batch sequential GitHub Actions workflow** (`.github/workflows/ple-eval.yml` / `ple-eval-all.yml`):

1. Add two **Repository Secrets** under **Settings → Secrets and variables → Actions**:

   * `HF_TOKEN`: Hugging Face read token with access to `google/physical-engineerings-last-exam`

   * `GEMINI_API_KEY`: Google AI Studio **Free tier** key (do **not** link a paid billing account)

2. Set **Actions** and **Codespaces** budgets to **\$0** under **Settings → Billing & licensing → Budgets and alerts**.

3. Open **Actions → GooglePLE Eval (Auto All Batches) → Run workflow** (leave `skip_done` checked).

How the auto-batch runner stays fast, free, and crash-proof:

* **10 sequential 3-task slices (`max-parallel: 1`, `fail-fast: false`)**: `0:3`, `3:6`, `6:9`, `9:12`, `12:15`, `15:18`, `18:21`, `21:24`, `24:27`, `27:29` — every batch gets a **fresh 6-hour timer** and **\~114 GB free disk**, downloading only its own 2–3 tasks instead of all 33,410 files.

* **Per-task loop with `timeout 90m` + immediate staging**: Calls `eval/run.py "$REPO_DIR" --tasks "$TASK" --trials 1` **one task at a time** (log prints `attempt 1: 1 task(s), 1 at a time`) and stages each finished task into `artifacts/` before moving on. One slow task or `429` stall never wipes out earlier tasks in the slice.

* **Rate-limit-safe proxy (`7.5s` pacer + `429 Retry-After` backoff)**: Binds to `0.0.0.0:8080`, strips `google-cloud/` for AI Studio, fails over from `gemini-3.8-flash` to `gemini-3.5-flash-lite` on `503`, and paces calls at \~8 RPM to stay under both the **15 RPM** and **250K input TPM** Free Tier caps. Note: AI Studio Free Tier caps `gemini-3.5-flash-lite` at **500 RPD** (resets `00:00 PT` / `11:00 AM GMT+3`), so plan \~3–4 daily waves if staying on one free model.

* **Auto-merge & validation (`merge_and_validate`)**: Downloads all `ple-batch-*` artifacts (`if: always()`), merges task folders + `artifacts/manifest.json`, runs `kit artifacts`, regenerates `figures/*.png`, and uploads one **`googleple-results-merged.zip`**.

* **Verified baseline (`0:2`, \~35 min total):** `fire-test-validation-memo` scored **`reward: 1.0`** (`CFDME-2025-041_Validation_Memo.docx`, reproduced across 2 runs); `data-hall-mep-routing` scored **`reward: 0.0`** (claimed `output/model.ifc` and `output/reconciliation.json` were missing on disk — fixed by `_verify_claimed_output_files()` in `agent.py`).

## Step 1: Prerequisites & Disk Space

* **Python 3.10+** (`3.12` recommended) and **Git**

* **Disk space:** At least **15–20 GB free** (`df -h /`) if running PLE Docker evaluations locally

* **LLM backend:** Google AI Studio (`GEMINI_API_KEY`), another OpenAI/Anthropic/Gemini endpoint, or a local `llama.cpp` `llama-server`

* **Hugging Face account:** Required to download the gated 29-task PLE dev dataset

## Step 2: Install Python Environment (`.venv`)

From inside `GooglePLE/`, deactivate Anaconda `base` first so `adk` and `pip` resolve inside `.venv`:

```
conda deactivate 2>/dev/null || true
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt



```

### Key Environment Variables

| Variable | Default | Purpose | 
| ----- | ----- | ----- | 
| `BASE_PATH` | `cwd` | Root workspace for files, `.agent_state/`, `custom_tools/`, and `notes/`. | 
| `GEM_DEV_ADK_MODEL` | `openai/gemma4-local` | LiteLLM model ID (e.g., `openai/gemini-3.5-flash-lite` or `openai/gemma-4`). | 
| `GEM_DEV_ADK_API_BASE` | `MODEL_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_GEMINI_BASE_URL` / `ANTHROPIC_BASE_URL` / `http://127.0.0.1:8080/v1` | Inference endpoint URL. | 
| `GEM_DEV_ADK_API_KEY` | `OPENAI_API_KEY` / `MODEL_API_KEY` / `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` / `local` | API key passed to `LiteLlm`. | 
| `GEM_DEV_PARALLEL_CANDIDATES` | `1` | Parallel attempts per specialist round (defaults to `1` for Free Tier RPM safety; set `3` for paid/multi-slot endpoints). | 
| `PLE_MODEL_API` | *(unset)* | Sponsored `google-cloud/<id>` override passed to `harness.py` / `serve.py`. | 
| `PLE_MAX_COLLAB_ROUNDS` | `5` | Maximum specialist + reviewer rounds per task. | 
| `PLE_MAX_EVOLUTION_PASSES` | `2` | Maximum `evolution_step` self-healing passes per task. | 
| `HF_TOKEN` | *(unset)* | Hugging Face read token for the gated PLE dev dataset. | 
| `PORT` | `8080` | Port for `serve.py` WebSocket server. | 

## Step 3: Run Locally (No Docker Required)

Use this step to test `GooglePLE` directly on your machine before running Docker evaluations.

### Option A — Google AI Studio

List available model IDs on your key first:

```
curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY" | grep -E '"name":'



```

Export your key and model (without inline `#` comments in `zsh`):

```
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

```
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

```
export BASE_PATH="$(pwd)"
export GEM_DEV_ADK_API_BASE="http://127.0.0.1:8080/v1"
export GEM_DEV_ADK_API_KEY="local"
export GEM_DEV_ADK_MODEL="openai/gemma-4"
export GEM_DEV_PARALLEL_CANDIDATES=1



```

### Launch

```
python harness.py \
  --workspace "$(pwd)" \
  --prompt "Verify unit conversion and inspect the workspace."



```

Or launch the ADK Web UI / CLI:

```
.venv/bin/adk web --port 8005
.venv/bin/adk run .



```

### Execution Flow

1. **`init_run` -> Parallel Specialists:** Records `original_prompt` and `run_id`, then dispatches to `developer_parallel_step` and `solver_parallel_step` (each inspects the workspace and `notes.md` before creating files or mocks), joining at `parallel_join`.

2. **Evidence-Gated Review (`manager_review_step`):** `managerAgent` verifies concrete passing execution/test `EVIDENCE` before returning `{"route": "done" | "developer" | "solver" | "parallel", "task": "..."}`.

3. **Context-Preserving Follow-Up (`collaboration_evaluator` -> `collaboration_router`):** Carries forward prior-round summaries and `notes.md` references up to `_MAX_COLLAB_ROUNDS` (`6`).

4. **Self-Healing Retry (`evolution_step`):** Inspects `.agent_state/agent_telemetry.jsonl`, builds missing `custom_tools/`, or appends behavioral rules via `evolve_agent_behavior`, then retries through `collaboration_router`.

## Step 4: Install Docker & Understand PLE Docker Images

`kit check` and `eval/run.py` require a running **Docker daemon**. You do **not** manually `docker pull` images beforehand—the `ple` kit builds them automatically:

1. **Builder & Harness Image (`kit check`):** Builds a `debian:bookworm` container, runs `install:` from `submission.yaml` into `/opt/harness/venv`, launches `serve.py` on `0.0.0.0:$PORT`, and runs a 120s smoke test.

2. **Task & Verifier Images (`eval/run.py`):** Downloads the 29 dev tasks (`~/.cache/plebench/tasks/`), builds task-specific verifier images (required for 17 of the 29 dev tasks), runs `GooglePLE` inside isolated containers (`2 CPUs, 4 GB RAM, read-only /opt/harness`), and exports `../GooglePLE/artifacts/`.

### Install Docker by Platform

#### Linux (Ubuntu / Debian — Recommended for `eval/run.py`)

```
sudo apt-get update
sudo apt-get install -y docker.io docker-buildx-plugin
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker
docker info



```

#### macOS 13+ (Apple Silicon or Intel)

Download and install **Docker Desktop** from `https://www.docker.com/products/docker-desktop/` (or `brew install --cask docker`), launch it, and verify:

```
open -a Docker
docker info



```

#### macOS 12 (Intel)

Do **not** run `brew install colima` or `brew install docker` on macOS 12—Homebrew has no prebuilt bottles for macOS 12 and compiles Go/QEMU from source, which can fill disk space. Instead, install **Docker Desktop 4.24.0 (Intel)** (last major series supporting macOS 12 Monterey) or run Steps 5–6 on a Linux VM with `>= 20 GB` free disk:

```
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

```
df -h /
brew cleanup --prune=all
rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew
docker system prune -af



```

### Option B: Run in GitHub Codespaces (When Local Disk or CPU Is Limited)

If your laptop is low on disk space or local CPU inference is too slow for `smoke`'s 600 s timeout, `.devcontainer/devcontainer.json` configures a **GitHub Codespace** with Python 3.12, Docker-in-Docker, and `uv` pre-installed (note: Kaggle Notebooks and Google Colab do not run a Docker daemon, so use Codespaces or a Linux VM for `kit check` and Docker-based `eval/run.py`):

1. Push `.devcontainer/devcontainer.json` to your GitHub repo, then open **Code -> Codespaces -> Create codespace on main**.

2. In the Codespace terminal, clone `ple` next to `GooglePLE` and verify Docker:

   ```
   git clone https://github.com/google-research/ple.git ../ple
   cd ../ple
   uv sync
   docker info
   
   
   ```

3. Start the lightweight AI Studio forwarder on port `8080` (rewrites `"gemini-3.8-flash"` to `"gemini-3.5-flash-lite"` for fast cloud responses without changing `submission.yaml`):

   ```
   export GEMINI_API_KEY="your_ai_studio_key"
   python3 - << 'EOF' &
   import json, os, urllib.request, urllib.error
   from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
   
   KEY = os.environ["GEMINI_API_KEY"]
   TARGET = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
   
   class H(BaseHTTPRequestHandler):
       def do_POST(self):
           n = int(self.headers.get("Content-Length", 0))
           body = json.loads(self.rfile.read(n))
           body["model"] = "gemini-3.5-flash-lite"
           req = urllib.request.Request(
               TARGET,
               data=json.dumps(body).encode(),
               headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
               method="POST",
           )
           try:
               with urllib.request.urlopen(req, timeout=120) as r:
                   data = r.read()
                   self.send_response(r.status)
                   self.send_header("Content-Type", "application/json")
                   self.end_headers()
                   self.wfile.write(data)
           except urllib.error.HTTPError as e:
               data = e.read()
               self.send_response(e.code)
               self.send_header("Content-Type", "application/json")
               self.end_headers()
               self.wfile.write(data)
   
   ThreadingHTTPServer(("127.0.0.1", 8080), H).serve_forever()
   EOF
   
   
   ```

4. Export your Hugging Face token, AI Studio frontier judge, and local forwarder, then run `kit check`, `eval/run.py`, `kit artifacts`, and `figures/generate_figures.py`:

   ```
   export HF_TOKEN="hf_your_token_here"
   export JUDGE_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
   export JUDGE_API_KEY="$GEMINI_API_KEY"
   export JUDGE_MODEL="gemini-3.1-pro-preview"
   export MODEL_PROXY_URL="http://127.0.0.1:8080/v1"
   export MODEL_PROXY_KEY="local"
   
   uv run python -m kit check ../GooglePLE
   uv run python eval/run.py ../GooglePLE
   uv run python -m kit artifacts ../GooglePLE
   uv run python eval/run.py --artifacts ../GooglePLE
   
   cd ../GooglePLE
   python figures/generate_figures.py
   git add -A && git commit -m "Add dev artifacts and writeup figures" && git push
   git rev-parse HEAD
   
   
   ```

5. After pushing to GitHub, **delete** the Codespace in GitHub's Codespaces UI so cached Docker images don't consume your free monthly storage quota.

### Option C: Run on a Temporary GCP Compute Engine VM (`gemini-3.8-flash` + `gemini-3.1-pro-preview`)

Because `kit check` and `eval/run.py` require a real Docker daemon, use a temporary **Compute Engine VM** rather than Cloud Run (which has no Docker daemon). Your VM calls Google's hosted Gemini API directly—no separate model server deployment is needed.

1. In the GCP Console, enable billing on your project and set a **Budget & Alert** (e.g. \$20–$30) under **Billing -> Budgets & alerts**.

2. Create a temporary `e2-standard-4` Debian 12 VM (50 GB disk, \~\$0.13/hr) and SSH in:

   ```
   gcloud compute instances create ple-eval      --zone=us-central1-a      --machine-type=e2-standard-4      --boot-disk-size=50GB      --image-family=debian-12      --image-project=debian-cloud
   
   gcloud compute ssh ple-eval --zone=us-central1-a
   
   
   ```

3. **Upload `GooglePLE` to the VM** (choose either GitHub or direct `gcloud compute scp`):

   * **Via GitHub (recommended):** Push from your Mac (`git push origin main`), then inside the VM run `git clone https://github.com/<your-username>/GooglePLE.git` (or `git pull` if already cloned).

   * **Direct from Mac (`gcloud compute scp`, skips `.venv`):**

     ```
     cd ../GooglePLE
     git archive --format=tar.gz -o /tmp/GooglePLE.tar.gz HEAD
     gcloud compute scp /tmp/GooglePLE.tar.gz ple-eval:~/ --zone=us-central1-a
     
     
     ```

     Then inside the VM unpack and initialize git:

     ```
     mkdir -p ~/GooglePLE && tar -xzf ~/GooglePLE.tar.gz -C ~/GooglePLE
     cd ~/GooglePLE && git init && git add -A && git commit -m "Sync from Mac"
     
     
     ```

4. Inside the VM, install Docker and run the automated evaluation + figure script (accepts either a GCP-billed `GEMINI_API_KEY` or `OPENROUTER_API_KEY`):

   ```
   sudo apt-get update && sudo apt-get install -y docker.io git curl
   sudo usermod -aG docker "$USER" && newgrp docker
   
   cd ~/GooglePLE
   export HF_TOKEN="hf_your_token_here"
   export GEMINI_API_KEY="your_paid_ai_studio_key"
   ./scripts/gcp_eval_and_visualize.sh
   
   
   ```

5. Update `WRITEUP.md` with your measured `artifacts/results.json` numbers, push to GitHub, and **delete the VM** so billing stops immediately:

   ```
   git add -A && git commit -m "Add dev artifacts and writeup figures" && git push
   git rev-parse HEAD
   exit
   
   
   ```

   ```
   gcloud compute instances delete ple-eval --zone=us-central1-a --quiet
   
   
   ```

### Option D: Run on Other Cloud Servers or Dedicated Linux Machines (AWS EC2, Azure, VPS, Workstation)

Most teams running dev evaluations outside GitHub Actions use a single **persistent Ubuntu Linux VM** (4+ vCPUs, 16 GB RAM, 150–200 GB SSD) running `eval/run.py` inside `tmux` or `screen`. The software stack (`docker`, `uv`, `harbor==0.20.0`, `eval/run.py`) is identical everywhere — the main difference is persistent Docker/HF caches and no 6-hour job limit.

#### Platform Comparison

| Platform | Typical Spec | Key Advantage | Main Trade-off | 
| ----- | ----- | ----- | ----- | 
| **GitHub Actions** (default `$0`) | `ubuntu-latest` ephemeral runners, 10 × 3-task slices | **\$0** on public repos, zero VM ops, clean reproducible logs | 6-hour job cap; rebuilds task images per job | 
| **GCP Compute Engine** (Option C) | `e2-standard-4` / `n2-standard-4`, 150–200 GB SSD | Persistent cache; direct Vertex AI access with paid billing | Hourly VM cost; post-Nov-16-2026 `$300` credits exclude Gemini API | 
| **AWS EC2** | `c6i.xlarge` or `m6i.xlarge` (Ubuntu 22.04/24.04), 150–200 GB `gp3` EBS | Persistent cache; easy S3 backup for `artifacts/`; pairs with AWS Bedrock or external API keys | Hourly EC2 + EBS cost | 
| **Azure / Generic Ubuntu VPS** | `Standard_D4s_v5` or any 4-vCPU / 16 GB RAM Linux server, 150–200 GB SSD | Persistent cache; no 6-hour kill; run inside `tmux` | Monthly/hourly server cost | 
| **Local Linux Workstation** | Spare PC with Docker + 150–200 GB free disk | Fastest iteration, persistent cache, no cloud VM billing | Needs stable internet and power for multi-hour runs | 

> **Stage 2 reminder:** Your dev machine does **not** affect Stage 2 runtime or score. Stage 2 evaluates your committed repo on Google's own isolated containers (`2 CPUs, 4 GB RAM, read-only /opt/harness, 6-hour limit per task`, with Google paying inference).

#### AWS EC2 Quick Start

Launch an Ubuntu 24.04 `m6i.xlarge` (or `c6i.xlarge`) instance with a **150–200 GB `gp3` EBS volume**, SSH in, and run:

```
sudo apt-get update && sudo apt-get install -y docker.io git curl tmux
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
newgrp docker

curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

git clone https://github.com/<your-username>/GooglePLE.git ~/GooglePLE
git clone --depth 1 https://github.com/google-research/ple.git ~/ple
cd ~/ple
uv sync
uv tool install harbor==0.20.0 --with websockets

```

Start a detached `tmux` session so SSH disconnects never stop the run:

```
tmux new -s ple-eval
export HF_TOKEN="hf_your_token_here"
export GEMINI_API_KEY="your_api_key_here"
export JUDGE_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export JUDGE_API_KEY="$GEMINI_API_KEY"
export JUDGE_MODEL="gemini-3.5-flash-lite"
export MODEL_PROXY_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
export MODEL_PROXY_KEY="$GEMINI_API_KEY"

cd ~/ple
uv run python eval/run.py ~/GooglePLE --trials 1
uv run python -m kit artifacts ~/GooglePLE

```

Optional backup to S3 (if AWS CLI is configured):

```
aws s3 sync ~/GooglePLE/artifacts s3://<your-bucket>/googleple-artifacts/

```

Detach from `tmux` with `Ctrl-B` then `D`, and reattach anytime with `tmux attach -t ple-eval`. **Stop or terminate the EC2 instance** once `artifacts/` is pushed to GitHub so billing stops immediately.

#### Azure / Generic Ubuntu VPS / Local Linux Server

Use the exact same install commands above on any persistent Ubuntu server (`4+ vCPUs`, `16 GB RAM`, `150–200 GB` free disk). To stay resilient against single-task hangs or rate-limit stalls, run tasks one at a time with a per-task timeout:

```
cd ~/ple
for TASK in $(uv run python -c "import yaml; d=yaml.safe_load(open('eval/dev_set.yaml')); print(' '.join(x if isinstance(x,str) else x['id'] for x in (d.get('tasks') if isinstance(d,dict) else d)))"); do
  echo "=== Running $TASK ==="
  timeout 90m uv run python eval/run.py ~/GooglePLE --tasks "$TASK" --trials 1 || echo "Skipped $TASK after timeout/error"
done
uv run python -m kit artifacts ~/GooglePLE

```

## Step 5: Install `uv`, Clone `../ple`, Validate & Run Dev Evaluation

Keep `google-research/ple` as a **sibling directory** (`../ple`, outside `GooglePLE/`) so kit/task files never bloat your submission repo.

### 5.1 Install `uv` and Clone `ple`

```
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

   ```
   export HF_TOKEN="hf_your_token_here"
   uv run python -c "import os; from huggingface_hub import HfApi; print(HfApi(token=os.environ['HF_TOKEN']).dataset_info('google/physical-engineerings-last-exam').id)"
   
   
   
   ```

### 5.3 Commit `GooglePLE` & Run `kit check`, `eval/run.py`, and `kit artifacts`

Ensure `GooglePLE` changes are committed first (`kit check` builds from your git commit):

```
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
>
> * If using AI Studio instead of `llama-server`, set `MODEL_PROXY_URL="https://generativelanguage.googleapis.com/v1beta/openai/"` and `MODEL_PROXY_KEY="$GEMINI_API_KEY"`.
>
> * For the 17 judge-graded dev tasks (`14` rubric + `3` checks-judge), also export `JUDGE_BASE_URL`, `JUDGE_API_KEY`, and `JUDGE_MODEL` (or check `uv run python eval/run.py --help`).
>
> * **Reproducibility rule:** `eval/run.py` writes a harness digest into `artifacts/manifest.json`. Do **not** modify `agent.py`, `solver_tools.py`, `harness.py`, or `serve.py` after running `eval/run.py`.

## Step 6: Prepare Writeup & Submit (GitHub + Kaggle)

### Stage 1 & Stage 2 Rules Summary

* **Timeline:** Final Submission Deadline **Jan 5, 2027 (11:59 PM UTC / Jan 6, 2027 2:59 AM GMT+3)**; Stage 1 judging complete **Jan 19, 2027** (Top 100 advance); Stage 2 results & winners **Jan 26, 2027**.

* **Stage 1 Writeup (100 pts, Top 100 advance):** `<= 2,000` words, a **Media Gallery cover image**, and **3 required figures** covering Insight & Failure Analysis (25), Engineering Reasoning (25), Cross-Model Generalizability across `>= 2` models (15), Efficiency & Scaling (20), and Clarity & Visuals (15). You can un-submit, edit, and re-submit until the deadline; un-submitted drafts are not judged.

* **Stage 2 Hidden Set (56 tasks x 3 runs = 168 runs):** Runs in isolated containers (`debian:bookworm`, 2 CPUs, 4 GB RAM, read-only `/opt/harness`, 6h/task limit) with Google's sponsored proxy (custom `.env` keys and web search blocked). Mean score `>= 0.138` qualifies for the performance-cost Pareto frontier; top 3 frontier systems ranked by mean score win prizes.

* **Target `model_api` in `submission.yaml`:** Currently `google-cloud/gemini-3.8-flash` (other sponsored IDs: `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.1-pro-preview`, `gemma-4-26b`, `claude-opus-5-5`, `gpt-oss-120b`, `glm-5.2`, `llama-4-maverick`).

### Collecting Benchmark Data for `WRITEUP.md` & `figures/`

1. **Extract dev scores, costs, and failures:** After `uv run python eval/run.py ../GooglePLE` completes, read `../GooglePLE/artifacts/results.json` (plus per-task verifier logs and `.agent_state/agent_telemetry.jsonl`) for your mean dev score, per-task `0.0`–`1.0` rewards, token/cost totals, failure categories, and Engineering Reasoning walkthrough.

2. **Run a 2+ model comparison (Criterion 3):** Run `eval/run.py` once with local `llama-server` (`gemma-4`) and once with Google AI Studio (`gemini-3.5-flash-lite` or `gemma-4-26b-a4b-it`), copying each `artifacts/results.json` to a separate backup (outside `GooglePLE/`) before the next run overwrites `artifacts/`.

3. **Run scaling/ablation checks (Criteria 1 & 4):** Compare `GEM_DEV_PARALLEL_CANDIDATES=1` vs `3` (or `PLE_MAX_COLLAB_ROUNDS=1, 3, 5`) to plot dev score vs. compute budget.

4. **Update figures & writeup:** Generate measured figures directly from `artifacts/results.json` (`python figures/generate_figures.py --artifacts-dir artifacts`, optionally adding `--extra-results ../model2_results.json --baseline-results ../baseline_results.json`) and replace all bracketed placeholders in `WRITEUP.md`.

### Submission Steps

1. Generate your 3 figures (`python figures/generate_figures.py` inside `GooglePLE/`) and update `WRITEUP.md` (`<= 2,000` words, Media Gallery cover image, 40-char commit SHA) with your measured dev scores, real failure walkthrough, cross-model comparison table, and local model/judge setup before **January 5, 2027 (23:59 UTC)**.

2. Verify `artifacts/` is unpacked (`<= 512 MiB`, `<= 10,000` files, no Git LFS or symlinks) and no `.env` or API keys are tracked.

3. Commit everything together, run a final `kit check`, and push to a **personal** GitHub repository:

   ```
   git -C ../GooglePLE add -A
   git -C ../GooglePLE commit -m "PLE harness submission"
   uv run python -m kit check ../GooglePLE
   git -C ../GooglePLE push origin main
   git -C ../GooglePLE rev-parse HEAD
   
   
   
   ```

   *(If your repo is private during the competition, install the `ple-submission` GitHub App and make the repo public at competition close.)*

4. On Kaggle (`https://www.kaggle.com/competitions/physical-engineerings-last-exam`), open **Writeups -> New Writeup**, upload a **Media Gallery cover image** plus your 3 figures, attach your GitHub repository URL under **Project Links**, paste the 40-character `git rev-parse HEAD` SHA at the top, document your local model and `JUDGE_MODEL` (if custom), and click **Submit**. *(Un-submitted drafts are not judged; direct submission on `ple-bench.com` is closed.)*

### Competition Snapshot (Updated Dec 2026)

* **Deadline:** January 5, 2027, 23:59 UTC (January 6, 2027, 02:59 GMT+3)

* **Prizes:** \$400,000 total ($250K / $100K / $50K); Top 100 Stage 1 Writeups advance to Stage 2

* **Stage 2 Evaluation:** 56 hidden test tasks × 3 runs (168 runs), **Claude Opus 5.5** judge, **0.138** minimum mean score on the performance-cost Pareto frontier (**14 Google-sponsored models**, including `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-helium`, `claude-opus-5-6`, `claude-sonnet-5-6`, `gemini-3.8-flash`)

### Citation

```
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

## Step 7: Monitor & Troubleshoot

### Telemetry & Logs

```
tail -f .agent_state/agent_telemetry.jsonl
grep '"status": "error"' .agent_state/agent_telemetry.jsonl
cat .agent_state/evolution_state.json



```

### Common Issues

| Symptom | Likely Cause | Fix | 
| ----- | ----- | ----- | 
| `dyld: Library not loaded: @rpath/libllama-server-impl.dylib` | `llama.cpp` was moved after building. | Run `install_name_tool -add_rpath "$(pwd)/llama.cpp/build/bin" ./llama.cpp/build/bin/llama-server`. | 
| `No module named 'mcp'` / `acompletion_with_mcp` | `litellm` missing `mcp` dependency. | `.venv/bin/pip install --upgrade mcp litellm` (included in `requirements.txt`). | 
| `404 models/... is not found` (AI Studio) | Model name not enabled on that key. | Query `/v1beta/models?key=$GEMINI_API_KEY` and set `GEM_DEV_ADK_MODEL="openai/<id>"`. | 
| `429 RESOURCE_EXHAUSTED` (5 RPM Free Tier) | 6 concurrent workers exceed Free Tier RPM. | Export `GEM_DEV_PARALLEL_CANDIDATES=1` and use `openai/gemini-3.5-flash-lite`. | 
| `Cannot connect to the Docker daemon` | Docker daemon not running. | Start Docker Desktop / Linux `docker` service before `kit check` or `eval/run.py`. | 
| `No space left on device` on macOS 12 `brew` | Homebrew compiling Go/QEMU from source. | `brew cleanup --prune=all && rm -rf ~/Library/Caches/Homebrew ~/Library/Logs/Homebrew`; avoid `brew` Docker builds on macOS 12. | 
| `GatedRepoError` from Hugging Face | Access not granted or `HF_TOKEN` unset. | Request access on the dataset page and `export HF_TOKEN="hf_..."`. | 
| `zsh: command not found: #` | Interactive `zsh` rejects inline `#` comments. | Paste commands without inline `#` comments. | 
| `[WARN] files: not committed: notes/...` | Local `harness.py` run created `notes/`. | Keep `notes/`, `workspace/`, and `attempts/` in `.gitignore`. | 
| `chmod: ... Input/output error` during `kit check` | Docker virtual disk full or overlayfs glitch on macOS. | Run `docker builder prune -f`, restart Docker Desktop, and keep `>= 8 GB` free SSD. | 
| `smoke: cancelled (timeout) after 597 s, 0 request(s)` | Local CPU `llama-server` too slow for 6 parallel tool-heavy prompts. | Use the AI Studio/OpenRouter proxy, GitHub Codespaces, or GCP Compute Engine VM. | 
| `HTTP 502: could not connect to host.docker.internal:8080` | Local proxy bound to `127.0.0.1` instead of `0.0.0.0`. | Bind `ThreadingHTTPServer(("0.0.0.0", PORT), H)` in `scripts/gcp_eval_and_visualize.sh`. | 
| `HTTP 503 UNAVAILABLE` on `gemini-3.8-flash` | Temporary AI Studio demand spike (not a billing error). | Keep `submission.yaml` on `google-cloud/gemini-3.8-flash` and let the proxy fail over to `gemini-3.5-flash-lite` (15 s timeout). | 
| `HTTP 404: models/gemini-2.5-flash is no longer available` | Deprecated free-tier model ID on new keys. | Use `gemini-3.5-flash-lite` as the fallback / local test model. | 
| `HTTP 429` on `gemini-3.1-pro-preview` | No free-tier quota for preview Pro models on AI Studio. | Test with `gemini-3.8-flash` / `gemini-3.5-flash-lite` on Free Tier; Google pays for Stage 2 inference. | 
| `GCP $300 credit` does not cover Gemini API / Vertex AI | Accounts created/upgraded on or after Nov 16, 2026 exclude generative AI APIs from the \$300 credit. | Use AI Studio Free Tier (no billing linked) or run via GitHub Actions (\$0). | 
| `The job was not started because your account is locked due to a billing issue` | GitHub billing address / payment verification incomplete. | Set billing address at `github.com/settings/billing`, set Actions & Codespaces budgets to `$0`, then re-run. | 
| `HTTP 429` during 33,410-file Hugging Face download | Per-IP rate limit on thousands of small files. | Let retries cool down and keep `actions/cache@v4` on `/home/runner/.cache/plebench/tasks` so reruns skip downloading. | 
| `[WARN] files: this clone is shallow` | Default `actions/checkout@v4` depth is `1`. | Add `with: fetch-depth: 0` under `actions/checkout@v4`. | 
| `No space left on device` on `ubuntu-latest` during all-29-task run | All 29 Harbor task images fill >114 GB simultaneously. | Run the 7-batch `max-parallel: 1` matrix with `docker system prune -af --volumes` between batches (each batch starts with fresh disk). | 
| `run.py: error: unrecognized arguments: ...` | `--tasks` takes a single comma-separated string, not space-separated args. | Pass `BATCH_CSV=$(IFS=,; echo "${BATCH[*]}")` and `--tasks "$BATCH_CSV"`. | 
| `RateLimitError: 429 ... limit: 15, model: gemini-3.5-flash-lite` | Agent calls exceeded Free Tier **15 RPM**, **250K input TPM**, or **500 RPD** caps. | Keep the proxy's `7.5s` pacer (\~8 RPM) and `Retry-After` backoff enabled. Daily RPD resets at `00:00 PT` (`11:00 AM GMT+3`); check `aistudio.google.com/rate-limit` for separate `Gemma 4` free-tier buckets. | 
| `Harbor is not installed` | `eval/run.py` requires Harbor CLI `0.20.0`. | Run `uv tool install harbor==0.20.0 --with websockets` before `eval/run.py`. | 
| `Invalid pattern '../ple/runs/**/agent/*'` in `upload-artifact@v4` | Relative parent paths (`..`) are rejected by `actions/upload-artifact@v4`. | Print the tail of `serve.log` / `google-ple-harness.txt` directly in an `if: failure()` step. | 
| `attempt 1: 3 task(s), 1 at a time` then canceled at 6h with `No files were found with the provided path: artifacts/` | Passing multiple tasks into one `eval/run.py` call exports `artifacts/` only after every task in that call finishes. | Loop one task at a time (`timeout 90m uv run python eval/run.py "$REPO_DIR" --tasks "$TASK" --trials 1`), stage `artifacts/` after each task, and upload with `if: always()`. | 
