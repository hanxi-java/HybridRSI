"""CPU-only task checks with local byte tokenization and invented questions."""

import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hybridrsi import glm54_accuracy as acc


class Tokenizer:
    chat_template = "offline"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, reasoning_effort="max"):
        return f"<system>{reasoning_effort}<user>" + messages[0]["content"] + "<assistant><think>"

    def encode(self, text, *, add_special_tokens, verbose):
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens):
        return bytes(ids).decode()


def result(item, text, *, eos=True, finish="stop"):
    return dict(prompt_ids=item["prompt"].copy(), token_ids=list(text.encode())+([256] if eos else []),
                text=text, finish_reason=finish)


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

    def test_gpqa_seed_formats_subset_and_separation(self):
        questions = [dict(question=f"Pick the pet in group {i}.", choices=["cat", "oak", "elm", "pine"],
                          answer="A") for i in range(198)]
        with TemporaryDirectory() as td:
            path, lines = Path(td)/"qa.json", Path(td)/"qa.jsonl"
            path.write_text(json.dumps({"train": questions}), encoding="utf8")
            lines.write_text("\n".join(map(json.dumps, questions)), encoding="utf8")
            def build(file, **opts):
                return acc.build_suite(Tokenizer(), gpqa=file, math_count=0, lengths=(), **opts)

            suite = build(path)
            rows = suite["cases"]
            self.assertEqual(len(rows), 198)
            self.assertEqual(rows, build(lines)["cases"])
            self.assertNotEqual(rows, build(path, seed=55)["cases"])
            self.assertEqual(set(c["answer"] for c in rows), set("ABCD"))
            for item in build(path, gpqa_limit=8)["cases"]:
                self.assertEqual(item, rows[item["meta"]["source_row"]-1])
                self.assertIn(item["answer"]+". cat", bytes(item["prompt"]).decode())
            with self.assertRaises(ValueError):
                build(path, gpqa_limit=199)
            inputs = acc.inference_suite(suite)
            self.assertEqual(set(inputs), {"cases"})
            self.assertEqual(set(inputs["cases"][0]), {"task", "case", "input_tokens", "max_tokens", "prompt"})
            inputs["cases"][0]["prompt"][0] = 0
            self.assertNotEqual(rows[0]["prompt"][0], 0)

    def test_optional_parquet_reader_is_local(self):
        row = {"Question": "Pick one", "Correct Answer": "choice", "Incorrect Answer 1": "red",
               "Incorrect Answer 2": "blue", "Incorrect Answer 3": "green"}
        reader = Mock(return_value=SimpleNamespace(to_pylist=lambda: [row]))
        pq = SimpleNamespace(read_table=reader)
        with TemporaryDirectory() as td, patch.dict(sys.modules, {"pyarrow": SimpleNamespace(parquet=pq),
                                                                   "pyarrow.parquet": pq}):
            path = Path(td)/"local.parquet"
            path.write_bytes(b"fixture")
            suite = acc.build_suite(Tokenizer(), gpqa=path, math_count=0, lengths=())
            reader.assert_called_once_with(path)
            self.assertEqual(len(suite["cases"]), 1)

    def test_exact_positions_complete_template_and_arithmetic(self):
        suite = acc.build_suite(Tokenizer())
        self.assertEqual(len(suite["cases"]), 24)
        outputs = {}
        observed = set()
        for item in suite["cases"]:
            raw, meta = bytes(item["prompt"]), item["meta"]
            self.assertTrue(raw.startswith(b"<system>low<user>"))
            self.assertTrue(raw.endswith(b"<assistant><think></think>\n"))
            self.assertTrue(meta["appended_think_close"])
            self.assertFalse(meta["thinking_open"])
            if item["task"] == "retrieval":
                n, d = item["input_tokens"], meta["depth"]
                observed.add((n, d))
                self.assertEqual(len(raw), n)
                self.assertEqual(meta["answer_start"], n*d//100)
                self.assertEqual(raw[meta["answer_start"]:meta["answer_end"]], item["answer"].encode())
                self.assertEqual(raw.count(item["answer"].encode()), 1)
            else:
                self.assertEqual(item["answer"], str(acc.math_answer(meta)))
            outputs[item["case"]] = result(item, item["answer"])
        self.assertEqual(observed, {(n, d) for n in (4096, 16384, 65536, 131072) for d in (10, 50, 90)})
        report = acc.score(suite, outputs, eos_ids=[256], tokenizer=Tokenizer())
        self.assertEqual(report["overall"]["correct"], 24)
        self.assertEqual(report["by_task"]["math"]["total"], 12)
        self.assertEqual(report["by_task"]["retrieval"]["total"], 12)
        self.assertEqual(report["by_length"]["131072"]["total"], 3)
        self.assertEqual(report["by_depth"]["10"]["total"], 4)
        self.assertFalse(report["official_score"])
        suite["cases"][0]["answer"] = "999999"
        with self.assertRaisesRegex(ValueError, "arithmetic key"):
            acc.score(suite, outputs)

    def test_template_loss_and_broken_alignment(self):
        bad = Tokenizer()
        bad.apply_chat_template = lambda *args, **kw: "<assistant><think>"
        with self.assertRaisesRegex(ValueError, "chat template"):
            acc.build_suite(bad, lengths=())
        class Unstable(Tokenizer):
            def encode(self, text, **opts):
                data = super().encode(text, **opts)
                if len(data) == 4096:
                    data[409] = 0
                return data
        with self.assertRaisesRegex(ValueError, "position"):
            acc.retrieval_case(Unstable(), 4096, 10)

    def test_native_reasoning_and_strict_final_answers(self):
        suite = acc.build_suite(Tokenizer(), lengths=(), math_count=1, enable_thinking=True)
        item = suite["cases"][0]
        self.assertTrue(bytes(item["prompt"]).startswith(b"<system>max<user>"))
        self.assertTrue(bytes(item["prompt"]).endswith(b"<assistant><think>"))
        pred = item["answer"]
        for text, correct in (("123</think>"+pred, 1), (pred, 0), (pred+"</think>17", 0),
                              ("guess 3</think>answer: "+pred, 1)):
            outputs = {item["case"]: result(item, text)}
            outputs[item["case"]]["text"] = pred
            report = acc.score(suite, outputs, eos_ids=[256], tokenizer=Tokenizer())
            self.assertEqual(report["overall"]["correct"], correct)
        for text in ("A or B", "I think A", "<think>C", "B\nC", "A</think>B", ""):
            self.assertIsNone(acc._prediction(text, "gpqa", False))
        for text in ("C", "c.", "Answer: C", "**C**", r"\boxed{C}", "<think>A</think>C"):
            self.assertEqual(acc._prediction(text, "gpqa", False), "C")
        self.assertIsNone(acc._prediction("123456789", "retrieval", False))
        self.assertIsNone(acc._prediction("42 units", "math", False))

    def test_denominator_includes_failed_missing_and_truncated(self):
        suite = acc.build_suite(Tokenizer(), lengths=(), math_count=9, max_tokens=16)
        cases = suite["cases"]
        outputs = {c["case"]: result(c, c["answer"]) for c in cases}
        outputs[cases[1]["case"]] = result(cases[1], cases[1]["answer"], eos=False)
        outputs[cases[2]["case"]] = result(cases[2], "99999999")
        outputs[cases[3]["case"]] = result(cases[3], "11 and 12")
        outputs[cases[4]["case"]] = result(cases[4], cases[4]["answer"].ljust(16), eos=False, finish="length")
        outputs[cases[5]["case"]] = dict(error="fixture")
        outputs[cases[6]["case"]]["prompt_ids"][0] += 1
        outputs[cases[7]["case"]]["token_ids"].append(100)
        del outputs[cases[8]["case"]]
        report = acc.score(suite, outputs, eos_ids=[256])
        self.assertEqual(report["overall"], dict(total=9, correct=2, accuracy=2/9, natural_eos=3,
                         stop_without_eos=1, wrong=1, invalid_answer=1, truncated=1, failed=3, missing=1))
        self.assertEqual(report["rows"][7]["reason"], "tokens_after_eos")
        self.assertEqual(report["rows"][6]["reason"], "input_mismatch")

    def test_token_parity_includes_thinking_eos_and_missing_rows(self):
        suite = acc.build_suite(Tokenizer(), math_count=4, lengths=())
        cases = suite["cases"]
        a = {c["case"]: result(c, "<think>4</think>"+c["answer"]) for c in cases}
        b = deepcopy(a)
        b[cases[1]["case"]]["token_ids"][7] += 1
        b[cases[2]["case"]]["token_ids"].pop()
        del b[cases[3]["case"]]
        report = acc.compare(suite, a, b)
        self.assertEqual((report["equal"], report["different"], report["unavailable"]), (1, 2, 1))
        self.assertEqual(report["rows"][1]["first_difference"], 7)
        self.assertIsNone(report["rows"][2]["token_b"])
        self.assertEqual(report["rows"][2]["token_a"], 256)
        self.assertEqual(report["rows"][3]["reason_b"], "missing")


if __name__ == "__main__":
    unittest.main()
