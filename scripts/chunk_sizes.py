"""Check whether each reference phrase reaches the model in the top K passages."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from app import config, rag

from .common import isolated, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf")
    parser.add_argument(
        "--references", type=Path, default=config.ROOT / "tests/evidence.json"
    )
    parser.add_argument("--output")
    args = parser.parse_args()
    items = json.loads(args.references.read_text())
    vectors = {i["question"]: rag.query_vector(i["question"]) for i in items}
    report = {
        "embed": config.EMBED,
        "k": config.TOP_K,
        "overlap": config.OVERLAP,
        "results": {},
        "items": items,
    }
    for size in sorted({80, 140, 160, 250, config.CHUNK_SIZE}):
        with (
            patch.object(config, "CHUNK_SIZE", size),
            isolated(args.pdf) as (meta, _),
            patch.object(rag, "query_vector", vectors.__getitem__),
            patch.object(rag.llm, "chat", return_value={}) as model,
        ):
            report["topicId"] = meta["topicId"]
            for item in items:
                model.reset_mock()
                rag.answer(meta["topicId"], item["question"])
                context = ""
                if model.called:
                    prompt = model.call_args.kwargs["messages"][1]["content"]
                    context = prompt.split("\n\nStudent question:")[0]
                item.setdefault("hits", {})[size] = (
                    item["evidence"].casefold() in context.casefold()
                )
            report["results"][size] = {
                "chunks": meta["chunks"],
                "hits": sum(i["hits"][size] for i in items),
            }
            print(report["results"], flush=True)
    save(report, args.output)


if __name__ == "__main__":
    main()
