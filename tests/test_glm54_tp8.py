import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from hybridrsi import glm54 as g, glm54_tp8 as tp


class LauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = g.synthetic_suite()
        cfg = dict(model_id="glm54-test-v1", device="Ascend950DT", topology="single-tp8-ep8-pd-colocated",
                   engine_args=dict(model="/model", dtype="bfloat16", seed=54, quantization="ascend",
                                    kv_cache_dtype="bfloat16", tensor_parallel_size=8, enable_expert_parallel=True,
                                    enforce_eager=True, block_size=128, language_model_only=True))
        cls.cfg = g.prefill_configs(cfg)[4096]

    def test_isolated_allocation(self):
        alloc = tp.plan(self.cfg, self.suite, 8192, "screen", "off", 35)
        self.assertEqual(alloc["engine_args"]["max_num_batched_tokens"], 8192)
        self.assertEqual(self.cfg["engine_args"]["max_num_batched_tokens"], 4096)
        self.assertTrue(alloc["measure_deliveries"])
        for values in [(2048, "smoke", "off", 35), (8192, "record", "probe", 35),
                       (8192, "record", "verify", 35), (8192, "screen", "broadcast", 35),
                       (4096, "screen", "off", 35), (8192, "diagnostic", "off", 0)]:
            with self.assertRaises(ValueError):
                tp.plan(self.cfg, self.suite, *values)

    def test_lengths_and_order(self):
        smoke = list(tp.jobs(self.suite, "smoke", 4096))
        self.assertEqual([len(req["prompt"]) for _, _, req in smoke],
                         [128, 1, 2, 7, 8, 9, 4095, 4096, 4097, 8193])
        cap = list(tp.jobs(self.suite, "capacity", 4096))
        self.assertEqual(len(cap), 2)
        self.assertEqual((len(cap[1][2]["prompt"]), cap[1][2]["max_tokens"]), g.MATRIX[-1])
        pairs = list(tp.jobs(self.suite, "screen", 4096))[1:]
        self.assertEqual([r["prefill_chunk"] for _, _, r in pairs], [4096, 8192] * 4)
        for a, b in zip(pairs[::2], pairs[1::2]):
            self.assertEqual(a[2]["prompt"], b[2]["prompt"])
        jobs = list(tp.jobs(self.suite, "record", 8192))
        self.assertEqual([rep for case, rep, req in jobs], [-1, 0, 1, 2] * 4)
        self.assertTrue(all(req["prefill_chunk"] == 8192 for case, rep, req in jobs))

    def test_physical_and_effective_runtime(self):
        rank = NS(cfg=object(), chunk=8192, kv_bytes=1024, pages=NS(layout=NS(count=1099)))
        with patch.object(g, "_runtime", return_value=dict(effective_budget=8192)):
            runtime = tp.resolved(rank, {}, 4096)
            self.assertEqual((runtime["effective_budget"], runtime["allocation_chunk"]), (4096, 8192))
            rank.chunk = 4096
            with self.assertRaises(ValueError):
                tp.resolved(rank, {}, 4096)
