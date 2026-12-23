import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import config as C
from app import rag


@contextmanager
def isolated(path):
    if C.FAKE_MODELS:
        raise ValueError("Evaluations require real models. Unset FAKE_MODELS.")
    with tempfile.TemporaryDirectory() as temp, patch.object(rag, "STORE", Path(temp)):
        meta = rag.index(Path(path).read_bytes())
        print("Index", meta, flush=True)
        yield meta, np.load(rag.folder_for(meta["topicId"]) / "vectors.npy")


def score_questions(vectors, rows):
    query = np.vstack([rag.query_vector(row["q"]) for row in rows])
    return (query @ vectors.T).max(axis=1).tolist()


def save(report, path):
    if path:
        Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
