"""Score the running pipeline against frozen gold labels, without the web server."""

import argparse
import json
import re
from pathlib import Path

import guardrails
from app import config as C
from app import rag

from .common import isolated, save, score_questions


def review_flags(result):
    """Triage for a reader, independent of the frozen benchmark labels."""
    if not result["grounded"]:
        return []
    flags = []
    source = " ".join(s["text"] for s in result["sources"])
    answer = result["answer"]

    def numbers(text):
        return set(re.findall(r"(?<!\w)\d+(?:\.\d+)?", text))

    if numbers(answer) - numbers(source):
        flags.append("number absent from cited text")
    if not result.get("quote") or result["quote"] not in source:
        flags.append("missing or invalid quote")
    seen = set()
    for sentence in re.split(r"(?<=[.!?])\s+", answer.strip()):
        normalized = guardrails.normalized(sentence)
        if normalized in seen:
            flags.append("repeated sentence")
        seen.add(normalized)
        terms = guardrails.concepts(sentence)
        if terms and not terms & guardrails.concepts(source):
            flags.append("sentence with no shared content words")
    return sorted(set(flags))


def judge(g, r):
    answer = r["answer"].casefold()
    grounded = r["grounded"]
    image = (r.get("image") or {}).get("id")
    valid = bool(r.get("quote")) and any(r["quote"] in s["text"] for s in r["sources"])
    if g.get("expect_quote_words"):
        valid = valid and all(
            w.casefold() in r["quote"].casefold() for w in g["expect_quote_words"]
        )
    gate = grounded != g["expect_refusal"]
    keywords = all(w.casefold() in answer for w in g["expect_words"])
    return {
        "review_flags": review_flags(r),
        "grounded": grounded,
        "image": image,
        "gate_ok": gate,
        "image_ok": image == g["expect_image"],
        "content_ok": gate
        and (valid and keywords if grounded else not r["sources"] and image is None),
        "pages": [s["page"] for s in r["sources"]],
        "answer": r["answer"],
        "quote": r.get("quote"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pdf")
    p.add_argument("--gold", default=C.ROOT / "tests/golden.json", type=Path)
    p.add_argument("--output")
    args = p.parse_args()
    gold = json.loads(args.gold.read_text())
    if not gold or len({g["q"] for g in gold}) != len(gold):
        raise ValueError("Expected unique questions")
    with isolated(args.pdf) as (meta, vectors):
        rows = []
        for g, score in zip(gold, score_questions(vectors, gold)):
            debug = {}
            result = rag.answer(meta["topicId"], g["q"], debug=debug)
            row = dict(
                q=g["q"],
                support_score=debug.get("support_score"),
                top_score=round(score, 5),
                **judge(g, result),
            )
            rows.append(row)
            print(
                f"{len(rows):2} {score:.3f} {g['q'][:45]:45} {row['grounded']} {row['image']} {row['content_ok']}",
                flush=True,
            )
        metrics = {
            key: sum(row[key] for row in rows)
            for key in ("gate_ok", "image_ok", "content_ok")
        }
        print(metrics, "of", len(rows))
        save(
            {
                "meta": meta,
                "chat": C.CHAT,
                "definition_bonus": C.DEFINITION_BONUS,
                "check_subject": C.CHECK_SUBJECT,
                "min_sim": C.MIN_SIM,
                "uncaptioned_penalty": C.UNCAPTIONED_PENALTY,
                "image_threshold": C.IMG_MIN_SIM,
                "k": C.TOP_K,
                "metrics": metrics,
                "flagged_answers": sum(bool(r["review_flags"]) for r in rows),
                "rows": rows,
            },
            args.output,
        )


if __name__ == "__main__":
    main()
