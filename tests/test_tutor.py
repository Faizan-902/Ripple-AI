import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

import tutor as t
from main import app


class TutorTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(t, "STORE", Path(temp)))
        self.client = self.enterContext(TestClient(app))
        self.enterContext(
            patch.object(
                t.httpx,
                "post",
                side_effect=AssertionError("Offline test attempted network access"),
            )
        )

    def test_invalid_requests(self):
        for raw in [b"hello", b"%PDF-corrupt"]:
            self.assertEqual(
                self.client.post(
                    "/upload", files={"file": ("test.pdf", raw)}
                ).status_code,
                400,
            )
        self.assertEqual(
            self.client.post(
                "/chat", json={"topicId": "bad", "question": " "}
            ).status_code,
            422,
        )
        self.assertEqual(self.client.get("/images/missing").status_code, 400)
        with pymupdf.open() as doc:
            doc.new_page()
            self.assertEqual(
                self.client.post(
                    "/upload", files={"file": ("empty.pdf", doc.tobytes())}
                ).status_code,
                422,
            )

    def test_pipeline(self):
        with (
            patch.object(t, "embed", lambda texts: np.ones((len(texts), 1))),
        ):
            with pymupdf.open() as doc:
                doc.new_page().insert_text((40, 60), "Vibrations produce sound.")
                raw = doc.tobytes()
            meta = self.client.post("/upload", files={"file": ("x.pdf", raw)}).json()
            self.assertEqual(meta["pages"], 1)
            self.assertNotIn("/sample", app.openapi()["paths"])
            topic = meta["topicId"]
            self.assertEqual(self.client.get("/chapters/" + topic).json(), meta)
            self.assertEqual(t.answer(topic, "What is on page 999?"), t.MISS)
            self.assertEqual(len(self.client.get("/images/" + topic).json()), 0)
            with patch.object(
                t,
                "ollama",
                return_value={
                    "message": {
                        "content": '{"quote":"this sentence is fabricated","answer":"incorrect"}'
                    }
                },
            ):
                self.assertEqual(t.answer(topic, "What is sound?"), t.MISS)
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_textbox(
                    (20, 20, 500, 550), "Leaves contain chlorophyll. " * 10
                )
                other = t.index(doc.tobytes())
                self.assertEqual(
                    self.client.get("/images/" + other["topicId"]).json(), []
                )

    def test_overview(self):
        self.assertTrue(t.overview_requested("What is this PDF about?"))
        self.assertTrue(t.overview_requested("Summarize the document"))
        self.assertFalse(t.overview_requested("Explain photosynthesis"))

    def test_quote_verification(self):
        text = "This sound which we hear is called an echo"
        source = [{"text": text}]
        self.assertEqual(
            t.verify_quote(text.replace("This", "The"), source), (text, source)
        )
        self.assertFalse(
            t.verify_quote("The sound which we hear is called thunder", source)[1]
        )

    def test_scan(self):
        with pymupdf.open() as source, pymupdf.open() as scan:
            page = source.new_page(width=560, height=140)
            page.insert_text(
                (30, 70), "The Atlas workshop starts at 9 AM in Room 42.", fontsize=21
            )
            target = scan.new_page(width=560, height=140)
            target.insert_image(
                target.rect,
                stream=page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes(),
            )
            raw = scan.tobytes()
            files = {"file": ("scan.pdf", raw)}
            self.assertEqual(self.client.post("/upload", files=files).status_code, 422)
            self.assertFalse(list(t.STORE.iterdir()))
            with patch.object(t, "embed", lambda texts: np.ones((len(texts), 1))):
                res = self.client.post("/upload", files=files, data={"ocr": "true"})
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["ocrPages"], 1)
                self.assertEqual(
                    self.client.post("/upload", files=files).status_code, 422
                )
            _, chunks = t.chunks_from(raw, False)
            self.assertTrue(chunks[0]["ocr"])
            self.assertIn("Room 42", chunks[0]["text"])

    def test_short_pdf(self):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((40, 60), "The capital of Japan is Tokyo.")
            pages, chunks = t.chunks_from(doc.tobytes(), False)
            self.assertEqual(pages, 1)
            self.assertIn("Tokyo", chunks[0]["text"])

    def test_figures(self):
        with (
            patch.object(t, "embed", lambda texts: np.ones((len(texts), 1))),
        ):
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.draw_circle((130, 140), 70, color=(0, 0, 0), fill=(0.2, 0.5, 0.6))
                page.insert_text((60, 229), "Figure 1: Lunar orbit")
                pix = page.get_pixmap(clip=pymupdf.Rect(50, 60, 210, 220))
                page.insert_image((50, 370, 210, 530), stream=pix.tobytes())
                page.insert_text((60, 550), "Figure 2: Solar eclipse")
                meta = t.index(doc.tobytes())
            topic = meta["topicId"]
            images = self.client.get("/images/" + topic).json()
            self.assertEqual(len(images), 2)
            for item in images:
                self.assertTrue(
                    self.client.get(item["url"]).content.startswith(b"\x89PNG")
                )
            for term in ["Lunar", "Solar"]:
                match = t.figures.choose(
                    t.folder_for(topic), term, np.array([0.65]), "", 1
                )
                self.assertIn(term, match["title"])
            self.assertIsNone(
                t.figures.choose(
                    t.folder_for(topic), "unrelated", np.array([0.3]), "", 1
                )
            )
            self.assertEqual(
                self.client.get("/images/" + topic + "/vectors.npy").status_code, 404
            )


if __name__ == "__main__":
    unittest.main()
