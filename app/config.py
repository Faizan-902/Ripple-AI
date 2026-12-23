"""Settings are read once at startup."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data"
CHAT = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED = os.getenv("EMBED_MODEL", "mxbai-embed-large")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "160"))
OVERLAP = int(os.getenv("CHUNK_OVERLAP", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.626"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.68"))
OCR = os.getenv("ENABLE_OCR", "1") != "0"
if not (
    0 <= OVERLAP < CHUNK_SIZE
    and 3 <= TOP_K <= 5
    and 0 <= MIN_SIM <= 1
    and 0 <= IMG_MIN_SIM <= 2
):
    raise ValueError("Invalid chunk, retrieval or threshold settings")
# Uncaptioned crops get their keywords from nearby prose, which is less reliable.
UNCAPTIONED_PENALTY = float(os.getenv("UNCAPTIONED_PENALTY", "0.40"))
CHECK_SUBJECT = os.getenv("CHECK_SUBJECT", "1") != "0"
DEFINITION_BONUS = float(os.getenv("DEFINITION_BONUS", "0.35"))
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"
if FAKE_MODELS:
    STORE = STORE / "dry-run"
