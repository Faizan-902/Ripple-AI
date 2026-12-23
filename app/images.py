"""Local per-document figure crops and retrieval."""

import hashlib
import json
import re
from collections import Counter

import numpy as np
import pymupdf as pdf

from . import config as C

CAP = re.compile(
    r"^(?:fig(?:ure)?|diagram|chart|illustration|plate|photo|image)\.?\s*(?:[\d.]+[a-z]?\s*)?[:\-–—]",
    re.IGNORECASE,
)
STOP = {
    "what",
    "where",
    "when",
    "which",
    "this",
    "that",
    "about",
    "from",
    "does",
    "with",
    "have",
    "show",
    "figure",
    "diagram",
    "image",
    "explain",
    "how",
    "why",
    "are",
    "the",
    "and",
    "for",
    "page",
    "can",
    "you",
    "pdf",
    "please",
    "picture",
}


def terms(text):
    return {
        w.rstrip("s")
        for w in re.findall(r"[^\W\d_]{3,}", text.lower())
        if w not in STOP
    }


def regions(page, blocks, images, repeated):
    bounds = page.rect * page.derotation_matrix
    area = bounds.get_area()
    rects = []
    for info in images:
        if info["digest"] in repeated:
            continue
        r = pdf.Rect(info["bbox"]) & bounds
        if r.get_area() < area * 0.78:
            rects.append(r)
    paths = [d for d in page.get_drawings() if d["rect"].get_area() < area * 0.4]
    if paths:
        rects.extend(
            page.cluster_drawings(drawings=paths, x_tolerance=9, y_tolerance=10)
        )
    merged = []
    for r in rects:
        r = r & bounds
        if (
            min(r.width, r.height) < 24
            or r.get_area() < area * 0.004
            or r.get_area() > area * 0.78
        ):
            continue
        for old in merged[:]:
            if (old + (-3, -3, 3, 3)).intersects(r):
                r |= old
                merged.remove(old)
        merged.append(r)
    for r in merged:
        if r.get_area() > area * 0.78:
            continue
        nearby = []
        for box, text in blocks:
            if box.x1 < r.x0 or box.x0 > r.x1:
                continue
            gap = max(box.y0 - r.y1, r.y0 - box.y1, 0)
            if gap < 125:
                nearby.append((gap + (8 if box.y1 < r.y0 else 0), text))
        nearby.sort()
        caption = next((s for gap, s in nearby if gap < 52 and CAP.match(s)), "")
        if not caption and not nearby and r.get_area() < area * 0.015:
            continue
        caption = re.sub(r"^(Fig\. [0-9.]+: )(?:\1)+", r"\1", caption)
        context = " ".join(s for _, s in nearby[:3] if s != caption)[:450]
        yield r, caption, context


def looks_like_qr(pix):
    """Check for three QR finder squares without decoding their contents."""
    if not 0.8 <= pix.width / pix.height <= 1.2 or min(pix.width, pix.height) < 48:
        return False
    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    dark = pixels[:, :, 0] < 100
    rows, cols = np.where(dark)
    if not len(rows):
        return False

    # Find horizontally and vertically symmetric 1:1:3:1:1 runs.
    def centers(line):
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        for i in range(0, len(edges) - 5, 2):
            widths = np.diff(edges[i : i + 6])
            unit = widths.sum() / 7
            if unit >= 1.5 and np.allclose(widths / unit, [1, 1, 3, 1, 1], atol=0.5):
                yield (edges[i + 2] + edges[i + 3]) // 2, unit

    top, left, right = rows.min(), cols.min(), cols.max()
    size = right - left
    corners = set()
    for y in range(top, min(pix.height, top + size + 1), max(1, size // 60)):
        for x, unit in centers(dark[y]):
            if (
                min(x - left, right - x) > size * 0.22
                or min(y - top, abs(top + size - y)) > size * 0.22
            ):
                continue
            if any(
                abs(c - y) <= unit and abs(u - unit) <= unit * 0.35
                for c, u in centers(dark[:, x])
            ):
                corners.add((x - left > size / 2, y - top > size / 2))
                if len(corners) >= 3:
                    return True
    return False


def extract(raw, folder, embed):
    items = []
    seen = set()
    with pdf.open(stream=raw, filetype="pdf") as doc:
        images = [page.get_image_info(hashes=True) for page in doc]
        counts = Counter(d for group in images for d in {i["digest"] for i in group})
        repeated = {d for d, n in counts.items() if n >= 3 and n >= len(doc) * 0.6}
        for page in doc:
            blocks = [
                (pdf.Rect(b[:4]), " ".join(b[4].split()))
                for b in page.get_text("blocks")
                if b[6] == 0
            ]
            for r, caption, context in regions(
                page, blocks, images[page.number], repeated
            ):
                clip = (r + (-6, -6, 6, 6)) * page.rotation_matrix & page.rect
                if clip.is_empty:
                    continue
                scale = min(2.5, 1200 / max(clip.width, clip.height))
                pix = page.get_pixmap(
                    matrix=pdf.Matrix(scale, scale), clip=clip, annots=False
                )
                if pix.color_topusage()[0] > 0.995:
                    continue
                digest = hashlib.sha256(pix.samples).digest()
                if digest in seen:
                    continue
                seen.add(digest)
                # Reserve the ordinal so filtering a QR does not renumber later figures.
                if not caption and looks_like_qr(pix):
                    continue
                name = f"figure-{len(seen)}"
                # A single-illustration page may carry a separate keyword legend.
                tags = ""
                if len(images[page.number]) == 1:
                    tags = next(
                        (
                            s.partition(":")[2]
                            for _, s in blocks
                            if s.lower().startswith("keywords:")
                        ),
                        "",
                    )
                    if tags:
                        caption = caption or next(
                            (s for _, s in blocks if CAP.match(s)), ""
                        )
                        context = " ".join(s for _, s in blocks if s != caption)[:450]
                pix.save(str(folder / (name + ".png")))
                title = caption[:120] or f"Figure {len(seen)}"
                desc = (caption + " " + context).strip() or title
                items.append(
                    {
                        "id": name,
                        "filename": name + ".png",
                        "page": page.number + 1,
                        "title": title,
                        "description": desc,
                        "keywords": sorted(terms(caption or context) | terms(tags)),
                        "url": f"/images/{folder.name}/{name}.png",
                    }
                )
    if items:
        vectors = embed([(i["title"] + " " + i["description"])[:700] for i in items])
        np.save(folder / "figures.npy", vectors)
    (folder / "images.json").write_text(json.dumps(items))
    return len(items)


def catalog(folder):
    path = folder / "images.json"
    return json.loads(path.read_text()) if path.exists() else []


def choose(folder, question, vector, answer, page):
    items = catalog(folder)
    if not items:
        return None
    scores = np.load(folder / "figures.npy") @ vector
    q = terms(question)
    a = terms(answer)
    best = None
    threshold = C.IMG_MIN_SIM
    for item, score in zip(items, scores):
        keys = set(item["keywords"])
        hits = len(q & keys)
        same = item["page"] == page
        # A shared topic word alone can connect many unrelated diagrams.
        # Accept a focused label or require another detail from the Q&A.
        descriptive = keys - {"fig", "ha", "was", "has", "its", "can"}
        shared = descriptive & (q | a)
        focused = len(descriptive) <= 2 and q <= descriptive and bool(q)
        if not focused and len(shared) < 2:
            continue
        if not q & descriptive:
            continue
        rank = (
            float(score)
            + 0.12 * min(hits, 3)
            + 0.04 * min(len(a & keys), 2)
            + 0.085 * same
        )
        if re.fullmatch(r"Figure \d+", item["title"]):
            rank -= C.UNCAPTIONED_PENALTY
        if rank > threshold:
            threshold = rank
            best = item
    return best
