"""Keep overlap inside a section and a single PDF page."""

import re

from fastapi import HTTPException

from . import config as C

HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)+\s+[A-Z]|(?:chapter|section)\s+\d+|#{1,4}\s+|[A-Z][A-Z ]{5,}$)"
)


def _flush(chunks, words, page, section):
    for start in range(0, len(words), C.CHUNK_SIZE - C.OVERLAP):
        chunks.append(
            {
                "page": page["page"],
                "ocr": page["ocr"],
                "section": section,
                "text": " ".join(words[start : start + C.CHUNK_SIZE]),
            }
        )
        if len(chunks) > 500:
            raise HTTPException(400, "Please upload a shorter chapter.")
        if start + C.CHUNK_SIZE >= len(words):
            break
    words.clear()


def chunk_pages(pages):
    chunks = []
    section = "Introduction"
    for page in pages:
        words = []

        continuation = False
        for block in page["blocks"]:
            line = " ".join(block.split())
            if continuation and re.fullmatch("[A-Z ]{2,40}", line):
                section += " " + line
                continuation = False
            elif len(line) <= 95 and (
                HEADING.match(line)
                or re.match(r"^(?:chapter|section)\s+\d+", line, re.I)
            ):
                _flush(chunks, words, page, section)
                section = line
                continuation = bool(re.fullmatch(r"\d+(?:\.\d+)+ [A-Z ]+", line))
            else:
                continuation = False
            words.extend(line.split())
        _flush(chunks, words, page, section)
    if sum(len(c["text"]) for c in chunks) < 3:
        raise HTTPException(
            422, "No readable text. Upload a searchable PDF or a clearer scan."
        )
    return chunks
