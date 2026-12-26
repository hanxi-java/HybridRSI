"""Exercise the real HybridRSI reader with a CPU-only GLM-5.4 worker double."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hybridrsi.experiment import evaluate, load_metrics
from hybridrsi.glm54 import MATRIX, _case, _digest, _timing, main, prefill_configs, run, synthetic_suite


def config():
    return dict(model_id="glm54-test-v1", device="cpu-test", topology="test-TP8",
                engine_args=dict(model="test-weights", dtype="bfloat16", seed=1,
                                 quantization=None, kv_cache_dtype="bfloat16",
                                 tensor_parallel_size=8, enable_expert_parallel=True,
                                 enforce_eager=False, compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY"),
                                 speculative_config=dict(method="mtp", num_speculative_tokens=1, enforce_eager=True)))


def resolved(args):
    spec = args.get("speculative_config")
    return NS(model_config=NS(model=args["model"], dtype="torch.bfloat16", seed=1,
                              quantization=None, max_model_len=132096,
                              enforce_eager=args.get("enforce_eager", True)),
              load_config=NS(load_format=args.get("load_format", "auto")),
              compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY" if spec else "NONE")),
              speculative_config=NS(**spec) if spec else None,
              scheduler_config=NS(max_num_seqs=1, enable_chunked_prefill=True,
                                  max_num_batched_tokens=args["max_num_batched_tokens"],
                                  max_num_scheduled_tokens=None),
              cache_config=NS(cache_dtype="bfloat16", block_size=128, enable_prefix_caching=False),
              parallel_config=NS(tensor_parallel_size=8, enable_expert_parallel=True, nnodes=1,
                                 pipeline_parallel_size=1, data_parallel_size=1,
                                 prefill_context_parallel_size=1, decode_context_parallel_size=1))


def output(request, first=10., gap=2.):
    prompt, n = request["prompt"], request["max_tokens"]
    ids = prompt if isinstance(prompt, list) else [1234] * int(prompt.split()[-1])
    packets = [[first + i * gap, 1] for i in range(n)]
    return dict(prompt_ids=ids, token_ids=[9] * n, hits=0, text="do not persist",
                spec=dict(num_spec_steps=n - 1, num_draft_tokens=n - 1, num_accepted_draft_tokens=0,
                          acceptance_histogram=[n - 1, 0]), metrics=dict(
                    ttft_ms=first, tpot_ms=gap, elapsed_ms=packets[-1][0] + 5,
                    token_gap_p95_ms=gap, token_gap_p99_ms=gap, packets=packets))


class GLM54Tests(unittest.TestCase):
    def setUp(self):
        self.configs = prefill_configs(config())
        self.cfg = self.configs[4096]
        self.suite = dict(warmup=1, reps=3, cases=[
            dict(case=f"real-{n}", input_tokens=n, max_tokens=m, prompt=f"private text {n}")
            for n, m in MATRIX
        ])
        self.worker = Mock()
        self.worker.infer.side_effect = output

        def create(options):
            self.worker.engine.vllm_config = resolved(options["engine_args"])
            return self.worker

        self.factory = Mock(side_effect=create)
        modules = patch.dict(sys.modules, {"hybridinfer": NS(create=self.factory)})
        modules.start()
        self.addCleanup(modules.stop)

    def test_case_generator_and_single_knob(self):
        suite = synthetic_suite()
        self.assertTrue(suite["synthetic"])
        self.assertEqual(suite, synthetic_suite(54))
        self.assertNotEqual(suite["cases"][0]["prompt"], synthetic_suite(55)["cases"][0]["prompt"])
        self.assertEqual([(len(c["prompt"]), c["max_tokens"]) for c in suite["cases"]],
                         [(4096, 2048), (16384, 1024), (65536, 1024), (131072, 1024)])
        for case in suite["cases"]:
            self.assertTrue(all(type(i) is int and 1000 <= i < 32000 for i in case["prompt"]))
        self.assertEqual(list(self.configs), [4096, 8192, 16384])
        for budget, cfg in self.configs.items():
            args = cfg["engine_args"]
            self.assertEqual(args["max_num_batched_tokens"], budget)
            self.assertEqual(args["max_model_len"], 132096)
            self.assertTrue(args["enable_chunked_prefill"])
            self.assertFalse(args["enable_prefix_caching"])
            self.assertNotIn("max_num_scheduled_tokens", args)
            self.assertEqual(args, dict(self.cfg["engine_args"], max_num_batched_tokens=budget))
        self.configs[8192]["engine_args"]["speculative_config"]["enforce_eager"] = False
        self.assertTrue(self.cfg["engine_args"]["speculative_config"]["enforce_eager"])
        suite["cases"][0]["prompt"][0] += 1
        with self.assertRaises(ValueError):
            run(self.cfg, suite)
        self.factory.assert_not_called()

    def test_cli_generate_and_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            seed, cases, ref, report = [root / f"{k}.json" for k in ("base", "cases", "ref", "out")]
            seed.write_text(json.dumps(config()), encoding="utf8")
            main(["--generate-cases", "--seed", "42", "--output", str(cases)])
            main(["--generate-configs", "--config", str(seed), "--output", str(root / "scan")])
            args = ["--cases", str(cases), "--config"]
            main(args + [str(root / "scan/4096.json"), "--output", str(ref)])
            main(args + [str(root / "scan/16384.json"), "--reference", str(ref), "--output", str(report)])
            actual = json.loads(report.read_text(encoding="utf8"))
            self.assertTrue(actual["synthetic"])
            self.assertEqual(actual["max_num_batched_tokens"], 16384)
            self.assertEqual(actual["runtime"]["effective_budget"], 16384)
            self.assertEqual(len(load_metrics(actual)), 4)
            with self.assertRaises(SystemExit):
                main(["--generate-cases", "--output", str(cases)])

    def test_real_evaluator_and_per_case_lengths(self):
        ref = run(self.cfg, self.suite)
        self.factory.assert_called_once_with(dict(model="glm54", backend="vllm_ascend",
                                                  engine_args=self.cfg["engine_args"]))
        self.assertTrue(ref["reference_ready"])
        self.assertFalse(ref["passed"])
        with self.assertRaises(ValueError):
            load_metrics(ref)
        for text in ("private text", "do not persist", "token_ids", "test-weights"):
            self.assertNotIn(text, json.dumps(ref))
        self.assertEqual(ref["decode_tokens"], [2047, 1023, 1023, 1023])
        self.assertEqual([c.args[0]["max_tokens"] for c in self.worker.infer.call_args_list],
                         [2048] * 4 + [1024] * 12)
        self.assertTrue(all(c.args[0]["ignore_eos"] for c in self.worker.infer.call_args_list))
        base = run(self.cfg, self.suite, ref)
        self.worker.infer.side_effect = lambda req: output(req, gap=1.)
        report = run(self.configs[8192], self.suite, ref)
        self.assertEqual(self.worker.close.call_count, 3)
        self.assertEqual(self.worker.infer.call_count, 48)
        for row, (n, m) in zip(report["results"], MATRIX):
            self.assertEqual((row["length"], row["input_tokens"], row["max_tokens"]), (n, n, m))
            self.assertEqual((row["tokens"], row["checked_tokens"]), ((m - 1) * 3, m * 3))
            self.assertEqual((row["ttft_ms"], row["tpot_ms"], row["p95_ms"]), (10, 1, 1))
            self.assertEqual(row["last_token_ms"], 10 + m - 1)
            self.assertEqual(row["prefix_hits"], [0, 0, 0])
            self.assertEqual(row["samples"][0]["spec"]["num_spec_steps"], m - 1)
        required = [[f"real-{n}", n, 1] for n, _ in MATRIX]
        # Reader compatibility only. Reusing mock reports does not establish performance.
        self.assertTrue(evaluate([(base, report)] * 3, {"required": required})["accepted"])

    def test_delivery_packets_and_independent_medians(self):
        metrics = _timing(dict(packets=[[0, 0], [1, 20], [4, 1], [10, 1], [20, 0]]), 22)
        self.assertEqual((metrics["ttft_ms"], metrics["last_token_ms"]), (1, 10))
        self.assertEqual(metrics["tpot_ms"], 9 / 21)
        self.assertEqual((metrics["token_gap_p95_ms"], metrics["token_gap_p99_ms"]), (3, 6))
        req = dict(prompt=[1, 2], max_tokens=3)
        self.worker.infer.side_effect = [
            output(req, 999, 999), output(req, 100, 1), output(req, 2, 2), output(req, 1, 3)]
        row = _case(self.worker, dict(req, case="demo", input_tokens=2), self.suite, None, mtp=True)
        self.assertEqual((row["ttft_ms"], row["tpot_ms"], row["last_token_ms"], row["p95_ms"]),
                         (2, 2, 7, 3))
        for packets in ([], [[1, 3]], [[1, 1], [2, 1]], [[1, False]], [[2, 1], [1, 2]],
                        [[1, 1], [float("nan"), 2]], [[1, 1], [2, 3]], [[0, 1], [1, 2]]):
            with self.subTest(packets=packets), self.assertRaises(ValueError):
                _timing(dict(packets=packets), 3)
        with self.assertRaises(ValueError):
            _timing(dict(packets=[[1, 1], [4, 2]], tpot_ms=42), 3)

    def test_reference_and_engine_lock(self):
        ref = run(self.cfg, self.suite)
        trial = deepcopy(self.cfg)
        trial["engine_args"]["speculative_config"]["enforce_eager"] = False
        self.assertTrue(run(trial, self.suite, ref)["passed"])
        self.factory.reset_mock()
        trial["engine_args"]["max_num_batched_tokens"] = 8192
        with self.assertRaises(ValueError):
            run(trial, self.suite, ref)
        for delta in (dict(model="other"), dict(dtype="float16"), dict(seed=2), dict(revision="other"),
                      dict(quantization="ascend"), dict(kv_cache_dtype="int8"),
                      dict(tensor_parallel_size=4), dict(enable_expert_parallel=False),
                      dict(nnodes=2), dict(block_size=128), dict(enable_prefix_caching=True),
                      dict(max_model_len=131072), dict(max_num_scheduled_tokens=None),
                      dict(enable_chunked_prefill=False), dict(max_num_seqs=2)):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                run(dict(self.cfg, engine_args={**self.cfg["engine_args"], **delta}), self.suite, ref)
        for key in ("model", "dtype", "quantization", "seed", "kv_cache_dtype",
                    "enable_expert_parallel", "tensor_parallel_size", "enable_prefix_caching"):
            changed = deepcopy(self.cfg)
            del changed["engine_args"][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                run(changed, self.suite)
        for delta in (dict(model_id="other"), dict(device="other"), dict(topology="other")):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                run(dict(self.cfg, **delta), self.suite, ref)
        for delta in (dict(prefix_hits=[0, None, 0]), dict(prefix_hits=[0, False, 0]),
                      dict(prefix_hits=[1, 0, 0]), dict(input_tokens=4095), dict(max_tokens=1024),
                      dict(samples=[]), dict(checked_tokens=1024)):
            bad = dict(ref, results=[dict(ref["results"][0], **delta), *ref["results"][1:]])
            with self.subTest(keys=list(delta)), self.assertRaises(ValueError):
                run(self.cfg, self.suite, bad)
        self.factory.assert_not_called()

    def test_invalid_cases_before_loading(self):
        for delta in (dict(warmup=0), dict(reps=2), dict(max_tokens=1024),
                      dict(cases=[]), dict(cases=self.suite["cases"][::-1])):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                run(self.cfg, dict(self.suite, **delta))
        for delta in (dict(input_tokens=4096.), dict(max_tokens=1024), dict(prompt=[1] * 4095),
                      dict(prompt=[1] * 4097), dict(prompt=[True] * 4096), dict(case="real-16384")):
            suite = deepcopy(self.suite)
            suite["cases"][0].update(delta)
            with self.subTest(keys=list(delta)), self.assertRaises(ValueError):
                run(self.cfg, suite)
        self.factory.assert_not_called()

    def test_resolved_configuration_checked_before_warmup(self):
        self.factory.side_effect = None
        self.factory.return_value = self.worker
        for group, key, val in (("cache_config", "enable_prefix_caching", True),
                                ("parallel_config", "enable_expert_parallel", False),
                                ("model_config", "dtype", "torch.float16"),
                                ("load_config", "load_format", "dummy"),
                                ("model_config", "enforce_eager", True),
                                ("speculative_config", "method", "draft_model"),
                                ("speculative_config", "enforce_eager", False),
                                ("speculative_config", "draft_load_config", NS(load_format="dummy")),
                                ("speculative_config", "num_speculative_tokens", 2),
                                ("speculative_config", "rejection_sample_method", "synthetic"),
                                ("compilation_config", "cudagraph_mode", NS(name="NONE")),
                                ("scheduler_config", "max_num_batched_tokens", 1024),
                                ("scheduler_config", "max_num_scheduled_tokens", 2048)):
            self.worker.reset_mock()
            engine = self.worker.engine.vllm_config = resolved(self.cfg["engine_args"])
            setattr(getattr(engine, group), key, val)
            with self.subTest(key=key), self.assertRaises(ValueError):
                run(self.cfg, self.suite)
            self.worker.infer.assert_not_called()
            self.worker.close.assert_called_once_with()

    def test_explicit_real_loader_without_mtp(self):
        cfg = deepcopy(self.cfg)
        args = cfg["engine_args"]
        for key in ("speculative_config", "enforce_eager", "compilation_config"):
            args.pop(key)
        args["load_format"] = "safetensors"
        self.worker.infer.side_effect = lambda req: dict(output(req), spec=None)
        ref = run(cfg, self.suite)
        self.assertEqual(ref["runtime"]["target_mode"], "NONE")
        self.assertEqual(ref["runtime"]["load_format"], "safetensors")
        self.assertIsNone(ref["runtime"]["spec_method"])
        self.assertTrue(run(cfg, self.suite, ref)["passed"])

    def test_reject_synthetic_weights_and_acceptance(self):
        args = self.cfg["engine_args"]
        spec = args["speculative_config"]
        for delta in (dict(load_format="dummy"), dict(load_format="DUMMY"), dict(load_format="random"),
                      dict(model="fake-weights"), dict(model_weights="/tmp/dummy"),
                      dict(speculative_config=dict(spec, draft_load_config={"load_format": "dummy"})),
                      dict(speculative_config=dict(spec, rejection_sample_method="synthetic")),
                      dict(speculative_config=dict(spec, synthetic_acceptance_rates=[1.])),
                      dict(speculative_config=dict(spec, num_speculative_tokens=True)),
                      dict(speculative_config=dict(spec, enforce_eager=None)),
                      dict(compilation_config={"cudagraph_mode": "FULL"})):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                run(dict(self.cfg, engine_args=dict(args, **delta)), self.suite)
        self.factory.assert_not_called()
        for spec in (None, dict(num_spec_steps=0), dict(num_spec_steps=1, num_draft_tokens=1,
                                                       num_accepted_draft_tokens=2)):
            self.worker.infer.side_effect = [dict(output(self.suite["cases"][0]), spec=spec)]
            with self.assertRaises(ValueError):
                run(self.cfg, self.suite)

    def test_reference_recomputed_even_with_new_digest(self):
        ref = run(self.cfg, self.suite)
        self.factory.reset_mock()
        with self.assertRaises(ValueError):
            run(self.cfg, self.suite, dict(ref, evidence_digest="0" * 64))
        for change in ("config_digest", "ttft_ms", "p95_ms", "last_token_ms", "tpot_ms",
                       "positive_but_wrong", "missing_metric", "spec", "packets", "digest"):
            changed = deepcopy(ref)
            row = changed["results"][0]
            sample = row["samples"][0]
            if change == "config_digest":
                changed[change] = "a" * 64
            elif change == "positive_but_wrong":
                row["last_token_ms"] += .5
            elif change == "missing_metric":
                del sample["metrics"]["ttft_ms"]
            elif change == "spec":
                sample["spec"]["num_draft_tokens"] = 0
            elif change == "packets":
                sample["metrics"]["packets"][-1][0] += 1
            elif change == "digest":
                sample["output_digest"] = "f" * 64
            else:
                row[change] = -1
            changed.pop("evidence_digest")
            changed["evidence_digest"] = _digest(changed)
            with self.subTest(change=change), self.assertRaises(ValueError):
                run(self.cfg, self.suite, changed)
        self.factory.assert_not_called()

    def test_reject_unknown_cache_and_changed_ids(self):
        ref = run(self.cfg, self.suite)
        example = self.suite["cases"][0]
        valid = output(example)
        for delta in (dict(hits=None), dict(hits=False), dict(hits=1),
                      dict(prompt_ids=[1] * 4095), dict(token_ids=[9] * 1024),
                      dict(prompt_ids=[1] * 4096), dict(token_ids=[8] * 2048)):
            self.worker.reset_mock()
            self.worker.infer.side_effect = [valid, valid, dict(valid, **delta)]
            with self.subTest(keys=list(delta)), self.assertRaises(ValueError):
                run(self.cfg, self.suite, ref)
            self.worker.close.assert_called_once_with()
        for hits in (None, 1, False):
            self.worker.infer.side_effect = [dict(valid, hits=hits)]
            with self.assertRaises(ValueError):
                run(self.cfg, self.suite)
        self.worker.infer.side_effect = [valid, valid, dict(valid, token_ids=[8] * 2048)]
        with self.assertRaises(ValueError):
            run(self.cfg, self.suite)
        self.suite["cases"][0]["prompt"] = [1] * 4096
        self.worker.infer.side_effect = [valid]
        with self.assertRaises(ValueError):
            run(self.cfg, self.suite)


if __name__ == "__main__":
    unittest.main()
