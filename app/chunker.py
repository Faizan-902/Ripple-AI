"""Keep overlap inside a section and a single PDF page."""

import re

from fastapi import HTTPException

from . import config as C

HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)+\s+[A-Z]|(?:chapter|section)\s+\d+|#{1,4}\s+|[A-Z][A-Z ]{5,}$)"
)


def _flush(chunks, words, page, section):
    start = 0
    ends = [
        i
        for i, word in enumerate(words, 1)
        if re.search(r'[.!?]["”)]?$', word)
        and not re.fullmatch(r"(?:[A-Za-z]|Fig|Dr|Mr|Ms|Mrs|etc)\.", word)
    ]
    while start < len(words):
        stop = min(start + C.CHUNK_SIZE, len(words))
        if stop < len(words):
            # End at the last complete sentence. Long lists still have a hard cap.
            stop = max((i for i in ends if start + C.OVERLAP < i <= stop), default=stop)
        chunks.append(
            {
                "page": page["page"],
                "ocr": page["ocr"],
                "section": section,
                "text": " ".join(words[start:stop]),
            }
        )
        if len(chunks) > 500:
            raise HTTPException(400, "Please upload a shorter chapter.")
        if stop == len(words):
            break
        target = stop - C.OVERLAP
        # Prefer a boundary near the overlap target, never repeat a full window.
        start = min(
            (
                i
                for i in ends
                if start < i < stop
                and abs(i - target) <= C.OVERLAP // 2
                and i + C.CHUNK_SIZE > stop
            ),
            key=lambda i: abs(i - target),
            default=target,
        )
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
                or re.match(
                    r"^(?:(?:chapter|section)\s+\d+|supplementary diagram / )",
                    line,
                    re.IGNORECASE,
                )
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
