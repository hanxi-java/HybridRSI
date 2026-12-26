"""CPU-only task checks with local byte tokenization and invented questions."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hybridrsi import glm54_accuracy as acc


class Tokenizer:
    chat_template = "offline"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, reasoning_effort="max"):
        return f"<system>{reasoning_effort}<user>" + messages[0]["content"] + "<assistant><think>"

    def encode(self, text, *, add_special_tokens, verbose):
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens):
        return bytes(ids).decode()


class AccuracyTests(unittest.TestCase):
    def test_preserve_duplicate_distractors_but_reject_duplicate_key(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "questions.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["Question", "Correct Answer", "Incorrect Answer 1",
                                 "Incorrect Answer 2", "Incorrect Answer 3"])
                writer.writerow(["Question 1", "true choice", "red", "blue", "red"])
                writer.writerow(["Question 2", "true choice", "blue", "red", "red"])
            suite = acc.build_suite(Tokenizer(), gpqa=path, math_count=0, lengths=())
            for i, item in enumerate(suite["cases"], 1):
                text = bytes(item["prompt"]).decode()
                self.assertEqual(text.count(". red\n"), 2)
                self.assertIn(item["answer"]+". true choice", text)
                self.assertTrue(item["meta"]["duplicate_distractors"])
                self.assertEqual(item["meta"]["source_row"], i)
            with path.open("a", newline="", encoding="utf8") as f:
                csv.writer(f).writerow(["ambiguous", "true choice", " true choice ", "red", "blue"])
            with self.assertRaisesRegex(ValueError, "correct answer must be unique"):
                acc.build_suite(Tokenizer(), gpqa=path, math_count=0, lengths=())
