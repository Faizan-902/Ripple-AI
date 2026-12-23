#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
if ! .venv/bin/python -c 'import main, fastapi.testclient' 2>/dev/null; then
  uv pip install --python .venv/bin/python -r requirements.txt
fi
case "${1:-}" in
  "") exec .venv/bin/python -m unittest -v tests.test_tutor tests.test_retrieval tests.test_handout ;;
  --live) exec .venv/bin/python -m unittest -v tests.test_tutor tests.test_retrieval tests.test_handout tests.live_checks ;;
  *) echo "Usage: ./RunTests.command [--live]"; exit 2 ;;
esac
