#!/usr/bin/env bash
set -euo pipefail

# End-to-end GCP Compute Engine runner for GooglePLE:
# 1. Verifies Docker + uv + ple repo
# 2. Starts an OpenAI-compatible proxy for Gemini 3.8 Flash (if using OpenRouter/AI Studio)
# 3. Runs `kit check`, `eval/run.py`, `kit artifacts`, and `eval/run.py --artifacts`
# 4. Generates Writeup figures (`figures/generate_figures.py`) from `artifacts/results.json`
#
# Required env vars before running:
#   HF_TOKEN             HuggingFace read token with access to google/physical-engineerings-last-exam
#   GEMINI_API_KEY       Google AI Studio Paid Tier key (with GCP Billing enabled)
#                        OR set OPENROUTER_API_KEY instead of GEMINI_API_KEY

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLE_DIR="${PLE_DIR:-$(dirname "$REPO_DIR")/ple}"
PROXY_PORT="${PROXY_PORT:-8080}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker not found. Install Docker Engine first (Cloud Run does not provide a Docker daemon; use a Compute Engine VM)." >&2
  exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$PLE_DIR" ]; then
  git clone https://github.com/google-research/ple.git "$PLE_DIR"
fi

cd "$PLE_DIR"
uv sync
if ! command -v harbor >/dev/null 2>&1; then
  uv tool install harbor==0.20.0 --with websockets
fi

if [ -n "${OPENROUTER_API_KEY:-}" ]; then
  TARGET_URL="https://openrouter.ai/api/v1/chat/completions"
  AUTH_KEY="$OPENROUTER_API_KEY"
  MODEL_PREFIX="google/"
  export JUDGE_BASE_URL="https://openrouter.ai/api/v1"
  export JUDGE_API_KEY="$OPENROUTER_API_KEY"
  export JUDGE_MODEL="${JUDGE_MODEL:-google/gemini-3.1-pro-preview}"
elif [ -n "${GEMINI_API_KEY:-}" ]; then
  TARGET_URL="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
  AUTH_KEY="$GEMINI_API_KEY"
  MODEL_PREFIX=""
  export JUDGE_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
  export JUDGE_API_KEY="$GEMINI_API_KEY"
  export JUDGE_MODEL="${JUDGE_MODEL:-gemini-3.5-flash-lite}"
else
  echo "Set GEMINI_API_KEY (AI Studio Paid Tier) or OPENROUTER_API_KEY first." >&2
  exit 1
fi

export TARGET_URL AUTH_KEY MODEL_PREFIX PROXY_PORT
python3 - << 'EOF' &
import json, os, time, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TARGET = os.environ["TARGET_URL"]
KEY = os.environ["AUTH_KEY"]
PREFIX = os.environ["MODEL_PREFIX"]
PORT = int(os.environ["PROXY_PORT"])

class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        m = body.get("model", "")
        if m.startswith("google-cloud/"):
            m = m.split("/", 1)[1]
        primary_m = f"{PREFIX}{m}" if (PREFIX and "/" not in m) else m
        fallback_m = os.environ.get("PROXY_FALLBACK_MODEL", "gemini-3.5-flash-lite")
        if PREFIX and "/" not in fallback_m:
            fallback_m = f"{PREFIX}{fallback_m}"
        candidates = [primary_m, fallback_m] if fallback_m != primary_m else [primary_m]
        last_code, last_data = 503, b'{"error":{"message":"proxy retry exhausted"}}'
        for model_name in candidates:
            body["model"] = model_name
            payload = json.dumps(body).encode()
            for attempt in range(1):
                req = urllib.request.Request(
                    TARGET,
                    data=payload,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=15) as r:
                        data = r.read()
                        self.send_response(r.status)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(data)
                        return
                except urllib.error.HTTPError as e:
                    last_code, last_data = e.code, e.read()
                    if e.code in (429, 500, 502, 503, 504) and attempt < 1:
                        time.sleep(2)
                        continue
                    break
                except Exception:
                    break
        self.send_response(last_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(last_data)

ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
EOF
PROXY_PID=$!
trap 'kill "$PROXY_PID" >/dev/null 2>&1 || true' EXIT

export MODEL_PROXY_URL="http://host.docker.internal:${PROXY_PORT}/v1"
export MODEL_PROXY_KEY="local"

uv run python -m kit check "$REPO_DIR"
uv run python eval/run.py "$REPO_DIR"
uv run python -m kit artifacts "$REPO_DIR"
uv run python eval/run.py --artifacts "$REPO_DIR"

cd "$REPO_DIR"
uv run --with matplotlib --with numpy python figures/generate_figures.py --artifacts-dir artifacts
echo "Done! Review artifacts/results.json and figures/*.png, update WRITEUP.md, then commit and push."
