import figures, re
from fastapi.responses import FileResponse
import json
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from threading import Lock
import tutor as t

app = FastAPI(title="Ripple AI Tutor")
lock = Lock()


class Question(BaseModel):
    topicId: str
    question: str = Field(max_length=800)
    previousQuote: str = Field(default="", max_length=500)


@app.post("/upload")
def upload(file: UploadFile):
    raw = file.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Choose a PDF under 20 MB.")
    if b"%PDF-" not in raw[:1024]:
        raise HTTPException(400, "Choose a valid PDF.")
    with lock:
        return t.index(raw)


@app.post("/chat")
def chat(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "Enter a question.")
    return t.answer(q.topicId, q.question.strip(), q.previousQuote)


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
    ):
        raise HTTPException(404, "Figure unavailable")
    return FileResponse(folder / filename, media_type="image/png")


app.mount("/", StaticFiles(directory=t.ROOT / "static", html=True))
