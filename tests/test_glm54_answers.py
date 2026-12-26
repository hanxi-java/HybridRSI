import io
import json
import unittest
from unittest.mock import Mock

from hybridrsi import glm54_answers as runner


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "model_id": "glm54-opd-w4a4-mxfp4-gptq-ceilx-r32",
            "device": "Ascend950DT",
            "topology": "single-tp8-ep8-pd-colocated",
            "engine_args": {
                "model": "/model",
                "tensor_parallel_size": 8,
                "enable_expert_parallel": True,
                "dtype": "bfloat16",
                "quantization": "ascend",
                "kv_cache_dtype": "bfloat16",
                "max_model_len": 132096,
                "max_num_batched_tokens": 4096,
                "max_num_seqs": 1,
                "enable_prefix_caching": False,
                "enable_chunked_prefill": True,
                "gpu_memory_utilization": 0.935,
                "block_size": 128,
                "seed": 54,
                "language_model_only": True,
                "enforce_eager": True
            }
        }
        self.c = dict(case="q", task="math", prompt=[15, 3], input_tokens=2, max_tokens=8)
        self.worker = Mock()
        self.answer = dict(prompt_ids=self.c["prompt"], token_ids=[8, 11],
                           hits=0, finish_reason="stop", spec=None)
        self.worker.infer.return_value = self.answer

    def test_inputs(self):
        for name in "AB":
            runner.validate(self.cfg, {"cases": [self.c]}, name)
        for rows in [[self.c] * 2, [self.c | dict(answer="1")],
                     [self.c | dict(meta={})], [self.c | dict(max_tokens=132096)]]:
            with self.assertRaises(ValueError):
                runner.validate(self.cfg, {"cases": rows}, "A")
        self.assertEqual(runner.options(self.cfg, "B")["moe_tp"], "off")
        self.assertEqual(runner.options(self.cfg, "A")["backend"], "vllm_ascend")

    def test_no_answer_or_fixed_length(self):
        f = io.StringIO()
        runner.execute(self.worker, [self.c], f)
        self.worker.infer.assert_called_once_with(dict(prompt=[15, 3], max_tokens=8, ignore_eos=False))
        self.assertEqual(json.loads(f.getvalue())["result"], self.answer)
        runner.execute(self.worker, [self.c], None)
        self.worker.infer.assert_called_with(None)

    def test_anomalies_recorded_before_abort(self):
        for diff in [dict(hits=2), dict(hits=None), dict(token_ids=[]), dict(finish_reason="length"),
                     dict(spec={}), dict(prompt_ids=[4, 8])]:
            f = io.StringIO()
            self.worker.infer.return_value = self.answer | diff
            with self.assertRaises(ValueError):
                runner.execute(self.worker, [self.c], f)
            self.assertIn("error", json.loads(f.getvalue())["result"])

    def test_length_is_preserved_for_scoring(self):
        f = io.StringIO()
        self.worker.infer.return_value = self.answer | dict(token_ids=[1] * 8, finish_reason="length")
        runner.execute(self.worker, [self.c], f)
        self.assertEqual(json.loads(f.getvalue())["result"]["finish_reason"], "length")
