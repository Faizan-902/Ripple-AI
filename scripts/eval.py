"""Score the running pipeline against frozen gold labels, without the web server."""

import argparse
import json
from pathlib import Path

from app import config as C
from app import rag

from .common import isolated, save, score_questions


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
            result = rag.answer(meta["topicId"], g["q"])
            row = dict(q=g["q"], top_score=round(score, 5), **judge(g, result))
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
                "rows": rows,
            },
            args.output,
        )


if __name__ == "__main__":
    main()
