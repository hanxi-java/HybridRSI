"""CPU-only Direct replay fixtures. No device or HybridInfer installation required."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hybridrsi import glm54 as g, glm54_direct as direct


def configs():
    cfg = dict(model_id="glm54-test-v1", device="Ascend950DT", topology="single-tp8-ep8-pd-colocated",
               engine_args=dict(model="test-weights", dtype="bfloat16", seed=54, quantization="ascend",
                                kv_cache_dtype="bfloat16", tensor_parallel_size=8, enable_expert_parallel=True,
                                enforce_eager=True, block_size=128))
    return g.prefill_configs(cfg)


def metadata(cfg):
    args = cfg["engine_args"]
    budget = args["max_num_batched_tokens"]
    runtime = dict(args, **g._execution(args), effective_budget=budget)
    runtime.pop("model")
    for key in g.PARALLEL:
        runtime.setdefault(key, 1)
    provenance = dict(weights_sha256="a"*64, stack_sha256="b"*64, source_sha256="c"*64,
                      device_ids=list(range(8)), rank_chunks=[budget]*8,
                      profiler=False, layer_sync=False, fallback_count=0)
    return dict(runtime=runtime, provenance=provenance)


def sample(req, budget, first, step):
    n, m = len(req["prompt"]), req["max_tokens"]
    packets = [[first + i*step, 1] for i in range(m)]
    metrics = dict(packets=packets, ttft_ms=first, elapsed_ms=packets[-1][0]+10,
                   tpot_ms=step, delivery_count=m, itl_samples=m-1, itl_ms=step, tokens_per_round=1.0,
                   decode_rounds=m-1, itl_source="one_step_per_delivery", itl_estimated=False,
                   prefill_chunk=budget, prefill_steps=(n-1)//budget+1, decode_steps=m-1,
                   cache_start=0, cache_end=n+m-1, cached_tokens=0, fallback_count=0)
    for q in (50, 95, 99):
        for key in ("token_gap", "itl"):
            metrics[f"{key}_p{q}_ms"] = step
    return dict(prompt_ids=req["prompt"], token_ids=[33]*m, hits=0, text="omit this",
                finish_reason="length", spec=None, metrics=metrics)


class DirectTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        variants = configs()
        self.a, self.b = variants[4096], variants[8192]
        # Shrink the repetition-heavy error fixtures. The CLI test restores the full matrix.
        self.small = patch.object(g, "MATRIX", ((8, 12), (16, 8), (24, 8), (32, 8)))
        self.small.start()
        self.addCleanup(self.small.stop)
        self.suite = dict(synthetic=False, warmup=1, reps=3, cases=[
            dict(case=str(n), input_tokens=n, max_tokens=m, prompt=[123]*n) for n, m in g.MATRIX])

    def record(self, path, index=0, side="A", reference=None, *, change=None, switch=False,
               incomplete=False, slow=False):
        cfg = self.b if side == "B" else self.a
        options = {} if incomplete else metadata(cfg)
        if switch:
            options["switches"] = dict(broadcast=side == "B")
        recorder = direct.Recorder(path, cfg, self.suite, reference=reference, **options)
        recorder.header["pid"] = 100 + index
        with patch.object(direct.time, "time_ns", side_effect=[2*index+1, 2*index+2]), recorder as rec:
            for i, (case, rep, req) in enumerate(direct.requests(self.suite)):
                self.assertIs(req["ignore_eos"], True)
                first = 100 + index + i/1000 if rep >= 0 else 10000 + index + i/1000
                step = (5 if slow else 1) if side == "B" else 2
                result = sample(req, cfg["engine_args"]["max_num_batched_tokens"], first, step)
                if change:
                    change(i, result)
                rec.add(case, rep, result)

    def experiment(self, **options):
        ref = self.root / "reference.jsonl"
        self.record(ref, **options)
        paths = []
        for index, side in enumerate("ABBAAB", 1):
            path = self.root / f"{index}.jsonl"
            self.record(path, index, side, ref, **options)
            paths.append(path)
        return self.a, self.suite, ref, self.b, [paths[i:i+2] for i in range(0, 6, 2)]

    def test_full_matrix_synthetic_cli(self):
        self.small.stop()
        self.suite = g.synthetic_suite()
        a, suite, ref, b, pairs = self.experiment()
        output = self.root / "audit.json"
        cmd = ["--reference", str(ref), "--output", str(output)]
        for name, obj in (("config-a", a), ("config-b", b), ("cases", suite)):
            g._write(self.root / name, obj)
            cmd.extend(["--"+name, str(self.root / name)])
        for pair in pairs:
            cmd.extend(["--pair", *map(str, pair)])
        with self.assertRaises(SystemExit) as ctx:
            direct.main(cmd)
        self.assertEqual(ctx.exception.code, 1)
        report = json.loads(output.read_text(encoding="utf8"))
        self.assertTrue(report["thresholds_met"] and report["diagnostic_only"])
        self.assertFalse(report["latency_passed"])
        self.assertEqual(report["blockers"], ["synthetic"])
        self.assertEqual([x["order"] for x in report["pairs"]], ["AB", "BA", "AB"])
        self.assertEqual(report["control"], "max_num_batched_tokens")
        self.assertNotIn("accepted", report)
        self.assertNotIn("omit this", ref.read_text(encoding="utf8"))
        for case in report["cases"]:
            self.assertEqual(len(case["ratios"]["tpot_ms"]), 3)
            for ratio in case["ratios"]["tpot_ms"]:
                self.assertAlmostEqual(ratio, .5)

    def test_single_switch_and_warmup_exclusion(self):
        self.b = deepcopy(self.a)
        report = direct.evaluate(*self.experiment(switch=True))
        self.assertEqual(report["control"], "switches.broadcast")
        self.assertTrue(report["latency_passed"] and report["manual_review_required"])
        self.assertEqual(report["reference"]["results"][0]["ttft_ms"], 100.002)

    def test_missing_evidence_only_diagnostic(self):
        report = direct.evaluate(*self.experiment(incomplete=True))
        self.assertFalse(report["latency_passed"])
        self.assertEqual(report["blockers"], ["runtime", "provenance"])

    def test_reject_relabeled_synthetic_prompt_and_drift_during_capture(self):
        relabeled = g.synthetic_suite()
        relabeled["synthetic"] = False
        del relabeled["seed"]
        with self.assertRaisesRegex(ValueError, "relabeled"):
            direct.Recorder(self.root / "fake", self.a, relabeled)
        opts = metadata(self.a)
        path = self.root / "changed"
        with direct.Recorder(path, self.a, self.suite, **opts) as rec:
            for i, (case, rep, req) in enumerate(direct.requests(self.suite, prefill_chunk=4096)):
                self.assertEqual(req["prefill_chunk"], 4096)
                rec.add(case, rep, sample(req, 4096, 100+i, 1))
            opts["provenance"]["fallback_count"] += 1
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            direct.evaluate(self.a, self.suite, path)

    def test_slow_decode_fails_gate(self):
        report = direct.evaluate(*self.experiment(slow=True))
        self.assertFalse(report["latency_passed"])
        self.assertIn("8/tpot_ms", report["failures"])
        self.assertIn("equal_weight_last_token_gain", report["failures"])

    def test_reject_mismatched_warmup_even_with_fresh_digest(self):
        a, suite, ref, b, pairs = self.experiment()
        for key in ("prompt_ids", "token_ids"):
            def corrupt(i, result):
                if i == 0:
                    result[key][5] += 1
            path = self.root / key
            self.record(path, 1, "A", ref, change=corrupt)
            pairs[0][0] = path
            with self.assertRaisesRegex(ValueError, f"rep -1: {key} first difference at index 5"):
                direct.evaluate(a, suite, ref, b, pairs)

    def test_reject_corrupt_counts_and_packet_timing(self):
        item = self.suite["cases"][0]
        original = sample(next(direct.requests(self.suite))[2], 4096, 100, 2)
        for key, val in (("hits", False), ("spec", {}), ("finish_reason", "stop"),
                         ("prefill_chunk", 8192), ("prefill_steps", 2), ("decode_steps", 12),
                         ("cache_start", 1), ("cache_end", 18), ("cache_end", 20),
                         ("fallback_count", 1), ("cached_tokens", False), ("itl_estimated", True),
                         ("itl_source", "packet_estimate"), ("tokens_per_round", True),
                         ("ttft_ms", 1), ("last_token_ms", 1), ("tpot_ms", 1), ("elapsed_ms", 1),
                         ("token_gap_p95_ms", 1), ("itl_p99_ms", 1), ("packets", [])):
            data = deepcopy(original)
            (data if key in data else data["metrics"])[key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                direct._sample(data, item, 4096, None, set())
        for key in ("elapsed_ms", "token_gap_p95_ms", "token_gap_p99_ms", "itl_ms"):
            data = deepcopy(original)
            del data["metrics"][key]
            with self.assertRaises(ValueError):
                direct._sample(data, item, 4096, None, set())
        repeat = deepcopy(original)
        for packet in repeat["metrics"]["packets"]:
            packet[0] = float(packet[0])
        seen = set()
        direct._sample(original, item, 4096, None, seen)
        with self.assertRaisesRegex(ValueError, "reused delivery"):
            direct._sample(repeat, item, 4096, None, seen)
        repeat["metrics"]["packets"].insert(0, [0, 0])
        with self.assertRaisesRegex(ValueError, "one token"):
            direct._sample(repeat, item, 4096, None, set())

    def test_abort_truncate_duplicate_extra_and_rewrite(self):
        path = self.root / "err"
        with self.assertRaises(MemoryError), direct.Recorder(path, self.a, self.suite):
            raise MemoryError
        with self.assertRaisesRegex(ValueError, "error"):
            direct.evaluate(self.a, self.suite, path)
        with self.assertRaises(FileExistsError):
            self.record(path)
        good = self.root / "good"
        self.record(good)
        self.assertEqual(direct.evaluate(self.a, self.suite, good)["kind"], "observation")
        original = good.read_bytes()
        for data in (original[:original.rfind(b"\n", 0, -1)], original + b"{}\n",
                     original.replace(b'"pid":100', b'"pid":101'), b'{"pid":2,'+original[1:]):
            bad = self.root / "copy"
            bad.write_bytes(data)
            with self.assertRaises(ValueError):
                direct.evaluate(self.a, self.suite, bad)

    def test_reject_order_pid_and_reference_changes(self):
        a, suite, ref, b, pairs = self.experiment()
        for bad in (pairs[:2], pairs[::-1], [pairs[0][::-1], *pairs[1:]]):
            with self.assertRaises(ValueError):
                direct.evaluate(a, suite, ref, b, bad)
        path = self.root / "wrong"
        self.record(path, 1, "A", pairs[0][1])
        pairs[0][0] = path
        with self.assertRaisesRegex(ValueError, "reference_sha256"):
            direct.evaluate(a, suite, ref, b, pairs)
        # Keep A1 in its original [3, 4] slot so only the duplicate reference PID is invalid.
        replacement = self.root / "pid"
        rec = direct.Recorder(replacement, a, suite, reference=ref, **metadata(a))
        rec.header["pid"] = 100
        with patch.object(direct.time, "time_ns", side_effect=[3, 4]), rec:
            for i, (case, rep, req) in enumerate(direct.requests(suite)):
                rec.add(case, rep, sample(req, 4096, 500+i, 2))
        pairs[0][0] = replacement
        with self.assertRaisesRegex(ValueError, "independent"):
            direct.evaluate(a, suite, ref, b, pairs)

    def test_reject_runtime_drift_and_mixed_controls(self):
        metadata_a = dict(metadata(self.a), switches={})
        for key, val in (("device_ids", [0]*8), ("profiler", True), ("stack_sha256", ""),
                         ("rank_chunks", [4096]*7+[8192]), ("fallback_count", 1), ("layer_sync", True),
                         ("block_size", 32), ("effective_budget", 8192), ("tensor_parallel_size", 16)):
            data = deepcopy(metadata_a)
            data["runtime" if key in data["runtime"] else "provenance"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                direct._evidence(data, self.a)
        for b, left, right in ((self.a, {}, {}), (self.a, {}, dict(x=True)),
                               (self.a, dict(x=False, y=False), dict(x=True, y=True)),
                               (self.b, dict(x=False), dict(x=True))):
            with self.assertRaises(ValueError):
                direct._control(self.a, b, left, right)


if __name__ == "__main__":
    unittest.main()
