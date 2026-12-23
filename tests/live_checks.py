"""Opt-in integration checks using local Ollama and an isolated PDF index."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient

import tutor
from main import app


class LiveTutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        store = patch.object(tutor, "STORE", Path(temp.name))
        store.start()
        cls.addClassCleanup(store.stop)
        cls.client = TestClient(app)
        cls.addClassCleanup(cls.client.close)
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((60, 80), "The Atlas workshop starts at 9 AM in Room 42.")
            page.draw_rect((60, 120, 260, 230), color=(0, 0, 0), width=3)
            page.insert_text((100, 180), "Room 42")
            page.insert_text((60, 250), "Figure 1: Atlas workshop location in Room 42")
            response = cls.client.post(
                "/upload", files={"file": ("atlas.pdf", doc.tobytes())}
            )
        if response.status_code != 200:
            raise RuntimeError(response.text)
        cls.topic = response.json()["topicId"]

    def ask(self, question):
        res = self.client.post(
            "/chat", json={"topicId": self.topic, "question": question}
        )
        self.assertEqual(res.status_code, 200, res.text)
        result = res.json()
        print(f"\n  Q: {question}\n  A: {result['answer']}", flush=True)
        return result

    def test_answer_source_and_diagram(self):
        result = self.ask("Where is the Atlas workshop held?")
        self.assertTrue(result["grounded"])
        self.assertRegex(result["answer"].lower(), r"room\s*42")
        source = result["sources"][0]
        self.assertEqual(source["page"], 1)
        self.assertIn(result["quote"], source["text"])
        self.assertIsNotNone(result["image"])
        url = result["image"]["url"]
        self.assertTrue(url.startswith(f"/images/{self.topic}/"))
        self.assertTrue(self.client.get(url).content.startswith(b"\x89PNG"))

    def test_instrument_answer_depends_on_uploaded_evidence(self):
        question = "Which part of a sitar or drum vibrates?"
        for text, supported in [
            (
                "Consider how a drum vibrates. Discuss the parts of musical instruments.",
                False,
            ),
            (
                (
                    "In a sitar the strings vibrate, while in a drum the stretched membrane "
                    "vibrates. These vibrations produce sound."
                ),
                True,
            ),
        ]:
            with self.subTest(supported=supported), pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_textbox((32, 32, 560, 790), text, fontsize=10)
                upload = self.client.post(
                    "/upload", files={"file": ("music.pdf", doc.tobytes())}
                )
                self.assertEqual(upload.status_code, 200)
                response = self.client.post(
                    "/chat",
                    json={"topicId": upload.json()["topicId"], "question": question},
                )
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["grounded"], supported)
                self.assertIsNone(result["image"])
                if supported:
                    self.assertIn("string", result["answer"].lower())
                    self.assertIn("membrane", result["answer"].lower())
                    self.assertTrue(result["quote"])
                    self.assertIn(result["quote"], text)
                else:
                    self.assertFalse(result["sources"])

    def test_unrelated_question(self):
        result = self.ask("What is photosynthesis?")
        self.assertFalse(result["grounded"])
        self.assertFalse(result["sources"])
        self.assertIsNone(result["image"])

    def test_comparison_is_grounded_in_an_unrelated_document(self):
        from tests.test_retrieval import pdf

        fact = "The northern trail is rocky while the southern trail is sandy."
        response = self.client.post(
            "/upload", files={"file": ("routes.pdf", pdf(fact))}
        )
        self.assertEqual(response.status_code, 200)
        reply = self.client.post(
            "/chat",
            json={
                "topicId": response.json()["topicId"],
                "question": "Compare the northern trail and the southern trail.",
            },
        )
        self.assertEqual(reply.status_code, 200)
        result = reply.json()
        self.assertTrue(result["grounded"], result)
        for term in ("rocky", "sandy"):
            self.assertIn(term, result["answer"].lower())
        self.assertIn(result["quote"], fact)
        self.assertIsNone(result["image"])
