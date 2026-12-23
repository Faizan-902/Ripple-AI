#!/bin/zsh
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [[ "${FAKE_MODELS:-0}" != 1 ]]; then
if ! curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  ollama serve &
  for i in {1..45}; do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then break; fi
    sleep 1
  done
fi
for model in "${CHAT_MODEL:-llama3.2:3b}" "${EMBED_MODEL:-mxbai-embed-large}"; do
  ollama show "$model" >/dev/null 2>&1 || ollama pull "$model"
done
fi
url=http://127.0.0.1:8765
if curl -fsS "$url/openapi.json" 2>/dev/null | grep -q 'Ripple AI Tutor'; then
  open "$url"
  exit 0
fi
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt
( for i in {1..60}; do
  if curl -fsS "$url/openapi.json" 2>/dev/null | grep -q 'Ripple AI Tutor'; then
    open "$url"
    break
  fi
  sleep 1
done ) &
exec .venv/bin/python -m uvicorn app.main:app --port 8765
