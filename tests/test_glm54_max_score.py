import unittest
from unittest.mock import Mock

from hybridrsi.glm54_max_score import grade, summary


class JudgeTests(unittest.TestCase):
    def check(self, text, reason="stop"):
        tok = Mock()
        tok.decode.return_value = text
        item = dict(case="gpqa-0001", task="gpqa", prompt=[1], meta={"thinking_open": True},
                    answer="B", max_tokens=3)
        raw = dict(case=item["case"], result=dict(prompt_ids=[1], finish_reason=reason,
                                                 token_ids=[2, 3, 4 if reason == "stop" else 5]))
        return grade(item, raw, [4], tok)

    def test_boundary(self):
        self.assertEqual(self.check("A</think> B")["status"], "correct")
        self.assertEqual(self.check("B</think> C")["status"], "wrong")
        for text in ("B", "B</think>", "</think>B</think>B", "<think> B </think>B", "</think>A or B"):
            self.assertEqual(self.check(text)["status"], "invalid_answer")
        self.assertEqual(self.check("A</think>B", "length")["status"], "truncated")

    def test_categories_and_running_denominator(self):
        rows = [self.check("A</think> B"), self.check("B"), self.check("</think>B", "length")]
        info = summary(rows, 198, None)
        self.assertIsNone(info["full_accuracy"])
        self.assertEqual((info["natural_eos"], info["correct"], info["truncated"], info["invalid_answer"]),
                         (2, 1, 1, 1))
        self.assertEqual(info["pending"], 195)
        self.assertEqual(summary(rows, 3, 0)["full_accuracy"], 1/3)
