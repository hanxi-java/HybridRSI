"""Use the GLM-5.4 report writer and a CPU-only engine double."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from hybridrsi import glm54 as g, glm54_pairs as gate


def fixture(draft=False, slow=False):
    cfg = dict(model_id="glm54-test-v1", device="cpu-test", topology="TP8",
               engine_args=dict(model="test-weights", dtype="bfloat16", seed=1, quantization=None,
                                kv_cache_dtype="bfloat16", tensor_parallel_size=8, enable_expert_parallel=True))
    variants = g.prefill_configs(cfg)
    a, b = variants[4096], variants[8192]
    if draft:
        a["engine_args"].update(enforce_eager=False, compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY"),
                                speculative_config=dict(method="mtp", num_speculative_tokens=1, enforce_eager=True))
        b = deepcopy(a)
        b["engine_args"]["speculative_config"]["enforce_eager"] = False
    cases = dict(warmup=1, reps=3, cases=[
        dict(case=str(n), input_tokens=n, max_tokens=m, prompt=str(n)) for n, m in g.MATRIX])

    def create(options):
        args = options["engine_args"]
        resolved = NS(
            model_config=NS(model="test-weights", dtype="bfloat16", quantization=None, seed=1,
                            max_model_len=g.CONTEXT, enforce_eager=not draft),
            parallel_config=NS(enable_expert_parallel=True, **{k: args.get(k, 1) for k in g.PARALLEL}),
            scheduler_config=NS(max_num_seqs=1, enable_chunked_prefill=True, max_num_scheduled_tokens=None,
                                max_num_batched_tokens=args["max_num_batched_tokens"]),
            compilation_config=NS(cudagraph_mode="FULL_DECODE_ONLY" if draft else "NONE"),
            speculative_config=NS(**args["speculative_config"]) if draft else None,
            cache_config=NS(block_size=128, enable_prefix_caching=False, cache_dtype="bfloat16"),
            load_config=NS(load_format="auto"))
        return NS(engine=NS(vllm_config=resolved), infer=infer, close=lambda: None)

    def infer(req):
        n, m = int(req["prompt"]), req["max_tokens"]
        first = (6000 if slow and trial else 10) + index / 1000
        packets = [[first + i * (1 if trial else 2), 1] for i in range(m)]
        spec = dict(num_draft_tokens=m-1, num_accepted_draft_tokens=0, num_spec_steps=m-1) if draft else None
        return dict(prompt_ids=[11]*n, token_ids=[9]*m, hits=0, metrics=dict(packets=packets), spec=spec)

    with patch.dict(sys.modules, {"hybridinfer": NS(create=create)}):
        index, trial = 0, False
        ref = g.run(a, cases)
        reports = []
        for index, side in enumerate("ABBAAB", 1):
            trial = side == "B"
            reports.append(g.run(b if trial else a, cases, ref))
    return a, b, cases, ref, [reports[i:i+2] for i in range(0, 6, 2)]


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_cli_order_and_manual_review(self):
        a, b, cases, ref, pairs = self.data
        with TemporaryDirectory() as td:
            root = Path(td)
            out = root / "latency.json"
            cmd = ["--output", str(out)]
            for key, val in zip(("config-a", "config-b", "cases", "reference"), (a, b, cases, ref)):
                g._write(root / key, val)
                cmd.extend(["--" + key, str(root / key)])
            for i, pair in enumerate(pairs):
                cmd.append("--pair")
                for j, report in enumerate(pair):
                    path = root / f"{i}-{j}"
                    g._write(path, report)
                    cmd.append(str(path))
            gate.main(cmd)
            actual = json.loads(out.read_text(encoding="utf8"))
            self.assertTrue(actual["latency_passed"] and actual["manual_review_required"])
            self.assertNotIn("accepted", actual)
            self.assertEqual([r["order"] for r in actual["pairs"]], ["AB", "BA", "AB"])
            for ratio in actual["cases"][0]["ratios"]["tpot_ms"]:
                self.assertAlmostEqual(ratio, .5)

    def test_draft_and_two_changes(self):
        a, b, cases, ref, pairs = fixture(draft=True)
        self.assertTrue(gate.evaluate(a, b, cases, ref, pairs)["latency_passed"])
        b["engine_args"]["max_num_batched_tokens"] = 8192
        with self.assertRaisesRegex(ValueError, "only"):
            gate.evaluate(a, b, cases, ref, pairs)

    def test_slow_first_token(self):
        result = gate.evaluate(*fixture(slow=True))
        self.assertFalse(result["latency_passed"])
        self.assertIn("4096/ttft_ms", result["failures"])
        self.assertIn("131072/last_token_ms", result["failures"])

    def test_reused_or_unordered(self):
        a, b, cases, ref, pairs = self.data
        for bad in (pairs[:2], [pairs[0], pairs[2], pairs[1]], [*pairs[:2], pairs[0]]):
            with self.assertRaises(ValueError):
                gate.evaluate(a, b, cases, ref, bad)

    def test_reuse_cannot_be_hidden_by_empty_packets(self):
        a, b, cases, ref, pairs = self.data
        copy = deepcopy(pairs[0])
        for report in copy:
            for row in report["results"]:
                for sample in row["samples"]:
                    sample["metrics"]["packets"].insert(0, [0, 0])
            del report["evidence_digest"]
            report["evidence_digest"] = g._digest(report)
        with self.assertRaisesRegex(ValueError, "reused delivery"):
            gate.evaluate(a, b, cases, ref, [*pairs[:2], copy])

    def test_mtp_step_count_and_type(self):
        counts = dict(num_spec_steps=2, num_draft_tokens=2, num_accepted_draft_tokens=1)
        for bad in (dict(num_spec_tokens=True), dict(num_spec_steps=2049)):
            with self.assertRaises(ValueError):
                g._check_spec(dict(counts, **bad), True, 2048)

    def test_reject_inconsistent_evidence_even_with_new_digest(self):
        a, b, cases, ref, pairs = self.data
        for path, val in ((["config_digest"], "a"*64), (["reference_digest"], "b"*64),
                          (["runtime", "effective_budget"], 8192), (["runtime", "block_size"], 32),
                          (["results", 0, "last_token_ms"], 1), (["results", 0, "max_tokens"], 1024),
                          (["results", 0, "samples", 0, "hits"], False),
                          (["results", 0, "samples", 0, "output_digest"], "e"*64),
                          (["results", 0, "samples", 0, "metrics", "packets", 0, 0], 1)):
            bad = deepcopy(pairs[0][0])
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = val
            del bad["evidence_digest"]
            bad["evidence_digest"] = g._digest(bad)
            with self.subTest(path=path), self.assertRaises(ValueError):
                gate.evaluate(a, b, cases, ref, [[bad, pairs[0][1]], *pairs[1:]])

    def test_equal_weight_median_of_ratios_and_limits(self):
        cases = self.data[2]["cases"]
        pairs = []
        for base, ratio in ((100, .95), (100, 1.), (10000, .5)):
            a = [dict.fromkeys(gate.METRICS, base) for _ in cases]
            b = [dict.fromkeys(gate.METRICS, base*ratio) for _ in cases]
            b[0].update(last_token_ms=base*1.05, p95_ms=base*1.05)
            pairs.append((a, b))
        result = gate._score(pairs, cases)
        self.assertTrue(result["latency_passed"])
        self.assertAlmostEqual(result["equal_weight_last_token_gain"], .025)
        for _, b in pairs:
            b[0]["p95_ms"] *= 1.01
            b[1]["tpot_ms"] *= 1.2
            b[2]["last_token_ms"] *= 1.05
        self.assertEqual(gate._score(pairs, cases)["failures"],
                         ["4096/p95_ms", "16384/tpot_ms", "equal_weight_last_token_gain"])


if __name__ == "__main__":
    unittest.main()
