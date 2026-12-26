import json
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from pathlib import Path
import time

from hybridrsi import glm54_max as m


class MaxTests(unittest.TestCase):
    def test_context_and_order(self):
        cfg = dict(model_id="glm54", device="Ascend950DT", topology="single-tp8-ep8-pd-colocated",
                   engine_args=dict(model="/model", dtype="bfloat16", kv_cache_dtype="bfloat16",
                                    quantization="ascend", enable_prefix_caching=False, max_num_seqs=1,
                                    enable_expert_parallel=True, enable_chunked_prefill=True, seed=54,
                                    max_num_batched_tokens=4096, tensor_parallel_size=8, enforce_eager=True,
                                    max_model_len=133888))
        suite = dict(cases=[dict(case=f"gpqa-{i:04d}", task="gpqa", input_tokens=2796,
                                 prompt=[1]*2796, max_tokens=131072) for i in range(1, 199)])
        checks = dict(matching_old_question_and_options=198, unclosed_think_start=198,
                      reasoning_effort="template-default Max", ignore_eos=False, max_prompt=2796)
        self.assertGreater(m.prepare(cfg, suite, checks)["timeout_s"], 131072)
        for invalid in [dict(ignore_eos=True), dict(unclosed_think_start=197), dict(reasoning_effort="low")]:
            with self.assertRaises(ValueError):
                m.prepare(cfg, suite, dict(checks, **invalid))
        with self.assertRaises(ValueError):
            m.prepare(cfg, dict(cases=suite["cases"][::-1]), checks)
        cfg["engine_args"]["max_model_len"] = 132096
        with self.assertRaises(ValueError):
            m.prepare(cfg, suite, checks)

    def test_counts_only_without_changing_output(self):
        rows = [NS(outputs=[NS(token_ids=[51, 32])], finished=True)]
        engine = NS(step=lambda: rows)
        state = dict(case="gpqa-0001", delivered=0, next_update=1, start=time.monotonic())
        with TemporaryDirectory() as d:
            m.observe(engine, Path(d), state)
            self.assertIs(engine.step(), rows)
            out = json.loads((Path(d)/"progress.json").read_text())
            self.assertEqual(out["tokens"], 2)
            self.assertNotIn("token_ids", out)
