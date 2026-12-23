"""Make a new, searchable study copy from a PDF and a local diagram catalog."""

import argparse
import json
from pathlib import Path

import pymupdf


def build(source, catalog, output):
    items = json.loads(catalog.read_text())
    if not items or len({i["id"] for i in items}) != len(items):
        raise ValueError("Provide diagrams with distinct IDs.")
    with pymupdf.open(source) as book:
        if not book.is_pdf or book.needs_pass or len(book) + len(items) > 100:
            raise ValueError("Use an unlocked PDF with room for the diagram pages.")
        for item in items:
            image = (catalog.parent / item["filename"]).resolve()
            if (
                not image.is_relative_to(catalog.parent.resolve())
                or image.suffix.lower() != ".png"
            ):
                raise ValueError("Each PNG must be inside the catalog folder.")
            page = book.new_page(width=612, height=792)
            page.insert_text(
                (48, 52), "Supplementary diagram  /  " + item["id"], fontsize=11
            )
            page.insert_image((48, 76, 564, 554), filename=str(image))
            for top, end, size, text in [
                (566, 615, 17, "Diagram: " + item["title"]),
                (616, 700, 13, item["description"]),
                (703, 765, 11, "Keywords: " + ", ".join(item["keywords"])),
            ]:
                if page.insert_textbox((48, top, 564, end), text, fontsize=size) < 0:
                    raise ValueError("Shorten the metadata for " + item["id"])
        raw = book.tobytes(garbage=3, deflate=True)
        if len(raw) > 20 * 1024**2:
            raise ValueError("The study copy exceeds 20 MB. Reduce image sizes.")
        with output.open("xb") as stream:
            stream.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "catalog", "output"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
