"""Measure similarity on a separate set, never modify runtime settings."""

import argparse
import json

from app import config as C
from app import rag

from .common import isolated, save

IN = [
    "How does a vibrating object produce sound?",
    "What is pitch?",
    "What is the audible range in humans?",
    "What is an echo?",
    "What is amplitude?",
    "What is ultrasound?",
]
OUT = [
    "Who won the cricket world cup?",
    "What is the capital of Italy?",
    "How does photosynthesis work?",
    "Who invented electricity?",
    "How do volcanoes form?",
    "What is the largest planet?",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--output")
    args = p.parse_args()
    rows = [{"q": q, "scope": q in IN} for q in IN + OUT]
    with isolated(args.pdf) as (meta, vectors):
        folder = rag.folder_for(meta["topicId"])
        chunks = json.loads((folder / "chunks.json").read_text())
        scores = []
        hybrid = []
        for row in rows:
            cosine = vectors @ rag.query_vector(row["q"])
            scores.append(float(cosine.max()))
            overlap = rag.lexical_overlap(row["q"], chunks)
            value = float(rag.support_score(cosine, overlap).max())
            hybrid.append(value)
            row["support"] = round(value, 5)
        for row, score in zip(rows, scores):
            row["score"] = round(score, 5)
            print(row)
        lo = min(scores[: len(IN)])
        hi = max(scores[len(IN) :])
        low = min(hybrid[: len(IN)])
        high = max(hybrid[len(IN) :])
        print("Hybrid minimum in / maximum out", low, high)
        report = {
            "threshold": C.MIN_SIM,
            "support_correct": sum(
                (s >= C.MIN_SIM) == row["scope"] for s, row in zip(hybrid, rows)
            ),
            "support_minimum_in": low,
            "support_maximum_out": high,
            "support_midpoint": (low + high) / 2 if low > high else None,
            "topicId": meta["topicId"],
            "model": C.EMBED,
            "minimum_in": lo,
            "maximum_out": hi,
            "suggested": (lo + hi) / 2 if lo > hi else None,
            "rows": rows,
        }
        print(
            "Raw cosine midpoint",
            report["suggested"] or "overlap: review retrieval, no clean cutoff",
        )
        print(
            "Support midpoint",
            report["support_midpoint"],
            "correct",
            report["support_correct"],
            "/",
            len(rows),
        )
        save(report, args.output)


if __name__ == "__main__":
    main()
