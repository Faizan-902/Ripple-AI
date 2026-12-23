import re
from collections import Counter
from pathlib import Path

import pymupdf
from fastapi import HTTPException

from .config import OCR, ROOT


def clean_block(text):
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if (
            lines
            and len(line) <= 65
            and (
                line == lines[-1]
                or (len(line) >= 4 and lines[-1].isupper() and lines[-1].endswith(line))
            )
        ):
            continue
        if lines and lines[-1].endswith(":") and line.startswith(lines[-1]):
            lines.pop()
        lines.append(line)
    return " ".join(lines)


def margin_key(block, height):
    # Count recurring short margin blocks, including alternating page headers.
    if block[1] > height * 0.11 and block[1] < height * 0.89:
        return ""
    label = clean_block(block[4])
    if len(label) > 65:
        return ""
    return re.sub(r"(?:^| )\d+$", " #", label).strip()


def extract_pages(raw, two_columns=False, *, ocr=OCR):
    if isinstance(raw, (str, Path)):
        raw = Path(raw).read_bytes()
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass or len(doc) > 100:
                raise HTTPException(400, "Choose an unlocked PDF of up to 100 pages.")
            pages = []
            margins = Counter()
            for page in doc:
                margins.update(
                    {
                        margin_key(b, page.rect.height)
                        for b in page.get_text("blocks")
                        if b[6] == 0
                    }
                )
            for page in doc:
                blocks = page.get_text("blocks")
                if two_columns or all(
                    sum(
                        1
                        for b in blocks
                        if lo <= b[0] / page.rect.width < hi
                        and len(b[4]) > 60
                        and b[2] - b[0] < page.rect.width * 0.49
                    )
                    >= 2
                    for lo, hi in [(0, 0.45), (0.45, 1)]
                ):
                    blocks.sort(key=lambda b: (b[0] > page.rect.width * 0.45, b[1]))
                text = []
                for b in blocks:
                    if b[6] != 0:
                        continue
                    key = margin_key(b, page.rect.height)
                    if key and margins[key] >= max(3, len(doc) * 0.3):
                        continue
                    line = clean_block(b[4])
                    if line and (len(line) > 65 or not text or line != text[-1]):
                        text.append(line)
                words = " ".join(text).split()
                # Image-only pages have no searchable text layer.
                scanned = False
                if ocr and len(" ".join(words)) < 20 and page.get_images():
                    dpi = min(
                        180, int(2600 * 72 / max(page.rect.width, page.rect.height, 1))
                    )
                    if dpi < 1:
                        raise HTTPException(400, "This scan is too large to read.")
                    try:
                        layer = page.get_textpage_ocr(
                            language="eng",
                            dpi=dpi,
                            full=True,
                            tessdata=str(ROOT / "tessdata"),
                        )
                        recognized = page.get_text(textpage=layer).split()
                        if len(" ".join(recognized)) > len(" ".join(words)):
                            words = recognized
                            scanned = True
                    except RuntimeError as exc:
                        raise HTTPException(
                            422,
                            f"Unable to read the scan on page {page.number + 1}. Try a searchable PDF.",
                        ) from exc
                pages.append(
                    {
                        "page": page.number + 1,
                        "ocr": scanned,
                        "blocks": [" ".join(words)] if scanned else text,
                    }
                )
            return pages
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Unable to read this PDF.") from exc
