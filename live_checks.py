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
            response = cls.client.post("/upload", files={"file": ("atlas.pdf", doc.tobytes())})
        if response.status_code != 200:
            raise RuntimeError(response.text)
        cls.topic = response.json()["topicId"]

    def ask(self, question):
        res = self.client.post("/chat", json={"topicId": self.topic, "question": question})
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

    def test_unrelated_question(self):
        result = self.ask("What is photosynthesis?")
        self.assertFalse(result["grounded"])
        self.assertFalse(result["sources"])
        self.assertIsNone(result["image"])
