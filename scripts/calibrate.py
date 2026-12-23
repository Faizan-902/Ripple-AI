"""Measure similarity on a separate set, never modify runtime settings."""

import argparse

from app import config as C

from .common import isolated, save, score_questions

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
        scores = score_questions(vectors, rows)
        for row, score in zip(rows, scores):
            row["score"] = round(score, 5)
            print(row)
        lo = min(scores[: len(IN)])
        hi = max(scores[len(IN) :])
        report = {
            "topicId": meta["topicId"],
            "model": C.EMBED,
            "minimum_in": lo,
            "maximum_out": hi,
            "suggested": (lo + hi) / 2 if lo > hi else None,
            "rows": rows,
        }
        print(
            "Suggested MIN_SIM",
            report["suggested"] or "overlap: review retrieval, no clean cutoff",
        )
        save(report, args.output)


if __name__ == "__main__":
    main()
