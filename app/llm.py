import hashlib
import json
import re

import httpx
import numpy as np
from fastapi import HTTPException

from . import config as C
from .config import EMBED, OLLAMA_URL


def ollama(endpoint, **payload):
    if C.FAKE_MODELS:
        if endpoint == "embed":
            vectors = np.zeros((len(payload["input"]), 512))
            for row, text in zip(vectors, payload["input"]):
                for token in re.findall(r"\w+", text.casefold()):
                    row[
                        int.from_bytes(
                            hashlib.sha256(token.encode()).digest()[:2], "big"
                        )
                        % 512
                    ] += 1
            return {"embeddings": vectors.tolist()}
        passage = (
            payload["messages"][-1]["content"]
            .removeprefix("Excerpts:\n")
            .split("\n\n")[0][:240]
        )
        return {
            "message": {
                "content": json.dumps(
                    {"quote": passage, "answer": "Dry run excerpt: " + passage}
                )
            }
        }
    try:
        response = httpx.post(
            OLLAMA_URL + "/api/" + endpoint,
            json=payload,
            timeout=180,
            trust_env=False,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError as error:
        raise HTTPException(
            503, f"Check Ollama and the {payload['model']} model."
        ) from error


def embed(texts, call=ollama):
    vectors = []
    for i in range(0, len(texts), 16):
        vectors.extend(
            call("embed", model=EMBED, input=texts[i : i + 16])["embeddings"]
        )
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def chat(messages, model, call=ollama):
    return call(
        "chat",
        model=model,
        messages=messages,
        stream=False,
        format="json",
        options={"temperature": 0, "num_predict": 350},
    )
