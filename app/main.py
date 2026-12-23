import json
import re
from threading import Lock

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import images as figures
from . import rag as t

app = FastAPI(title="Ripple AI Tutor")
lock = Lock()


class Question(BaseModel):
    topicId: str | None = None
    question: str = Field(max_length=800)
    previousQuote: str = Field(default="", max_length=500)


@app.post("/upload")
def upload(file: UploadFile, ocr: bool = Form(False)):
    raw = file.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Choose a PDF under 20 MB.")
    if not raw.lstrip().startswith(b"%PDF-"):
        raise HTTPException(400, "Choose a valid PDF.")
    with lock:
        return t.index(raw, ocr=ocr)


@app.post("/chat")
def chat(q: Question):
    if not q.question.strip():
        raise HTTPException(422, "Enter a question.")
    if not q.topicId or not re.fullmatch("[a-f0-9]{64}", q.topicId):
        raise HTTPException(
            404, "No active chapter. Upload a PDF before asking a question."
        )
    debug = {"top_score": None, "support_score": None, "retrieved_pages": []}
    result = t.answer(q.topicId, q.question.strip(), q.previousQuote, debug=debug)
    return {**result, "debug": debug}


@app.get("/chapters/{topicId}")
def chapter(topicId: str):
    return json.loads((t.folder_for(topicId) / "meta.json").read_text())


@app.get("/images/{topicId}")
def images(topicId: str):
    return figures.catalog(t.folder_for(topicId))


@app.get("/images/{topicId}/{filename}")
def crop(topicId: str, filename: str):
    folder = t.folder_for(topicId)
    if (
        not re.fullmatch(r"figure-[0-9]+\.png", filename)
        or not (folder / filename).is_file()
        or not any(i["filename"] == filename for i in figures.catalog(folder))
    ):
        raise HTTPException(404, "Figure unavailable")
    return FileResponse(folder / filename, media_type="image/png")


app.mount("/", StaticFiles(directory=t.ROOT / "static", html=True))
