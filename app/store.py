import hashlib
import json
import re

import numpy as np
from fastapi import HTTPException

from . import config as C
from . import images as figures


def index(raw, STORE, embed, chunks_from, *, ocr=False):
    topic = hashlib.sha256(b"ocr\0" + raw if ocr else raw).hexdigest()
    folder = STORE / topic
    signature = [C.EMBED, C.CHUNK_SIZE, C.OVERLAP, ocr, 6]
    if (
        not (folder / "meta.json").exists()
        or not (folder / "images.json").exists()
        or json.loads((folder / "meta.json").read_text()).get("indexConfig")
        != signature
    ):
        pages, chunks = chunks_from(raw, False, ocr=ocr)
        vectors = embed([c["text"] for c in chunks])
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", vectors)
        (folder / "chunks.json").write_text(json.dumps(chunks))
        meta = {
            "topicId": topic,
            "indexConfig": signature,
            "images": figures.extract(raw, folder, embed),
            "pages": pages,
            "chunks": len(chunks),
            "ocrPages": len({c["page"] for c in chunks if c.get("ocr")}),
        }
        (folder / "meta.json").write_text(json.dumps(meta))
    return json.loads((folder / "meta.json").read_text())


def folder_for(topic, STORE):
    if not re.fullmatch("[a-f0-9]{64}", topic):
        raise HTTPException(400, "Invalid topic ID.")
    if not (STORE / topic / "meta.json").exists():
        raise HTTPException(404, "Please upload the chapter again.")
    return STORE / topic
