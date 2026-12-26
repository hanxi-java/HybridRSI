from copy import deepcopy
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from hybridrsi import glm54 as g
from hybridrsi.evoinfer import _measure
from hybridrsi.experiment import optimize
from hybridrsi.fitness import Gate, KEYS, calibrate, decide, gains
from hybridrsi import fitness_worker


def vector(value):
    return dict.fromkeys(KEYS, value)


class FitnessTest(unittest.TestCase):
    def test_gate_boundaries_and_invalid_values(self):
        values = [.5] * 20 + [1.] + [0.] * 979
        gate = Gate()
        self.assertTrue(gate.check(values)["passed"])
        for gap in (.1, .50001, 1.00001):
            self.assertFalse(gate.check([*values[:-1], gap])["passed"])
        for bad in ([], [float("nan")], [float("inf")], [True], [-.01]):
            with self.assertRaises(ValueError):
                gate.check(bad)
        with self.assertRaises(ValueError):
            Gate(tau=1.)

    def test_aa_noise_and_sequential_decisions(self):
        noise = calibrate([vector(-.02), vector(0.), vector(.02)])
        self.assertAlmostEqual(noise["holdout.decode"]["threshold"], .04)
        near = decide([vector(.039)], noise)
        self.assertTrue(near["uncertain"])
        self.assertEqual(near["verdict"], "pooled")
        self.assertTrue(decide([vector(.041)], noise)["uncertain"])
        self.assertEqual(decide([vector(.04)], noise)["verdict"], "pooled")
        self.assertAlmostEqual(decide([vector(.1)] * 4, noise)["standard_error"]["dev.e2e"], .01)
        with self.assertRaises(ValueError):
            calibrate([vector(0)] * 2)

    def test_split_and_secondary_metric_cannot_be_ignored(self):
        noise = calibrate([vector(0.)] * 3)
        p = gains(vector(100.), vector(110.))
        self.assertEqual(decide([p], noise)["verdict"], "accepted")
        p["holdout.decode"] = 0.
        self.assertEqual(decide([p], noise, ["decode"])["verdict"], "no_gain")
        p["holdout.decode"] = -.04
        self.assertEqual(decide([p], noise, ["e2e"])["verdict"], "rejected_regression")
        del p["holdout.decode"]
        with self.assertRaises(ValueError):
            gains(vector(1.), p)

    def test_uncertain_remeasures_until_stable_or_budget(self):
        for extra, n, verdict in ((.30, 4, "accepted"), (.039, 5, "pooled")):
            t = Mock(policy={})
            t.pair.side_effect = [dict(gain=vector(x)) for x in
                                  (-.02, 0., .02, .039, .039, .039, extra, extra)]
            t.judge.return_value = {"candidate": {"passed": True}, "parent": {"passed": True}}
            t.slo.return_value = []
            receipt = {}
            _measure(t, {}, {}, dict(aa_pairs=3, pairs=3), receipt)
            self.assertEqual((len(receipt["measurements"]), receipt["verdict"]), (n, verdict))
            self.assertEqual(t.judge.call_count, n - 2)

    def test_glm_worker_keeps_reference_and_benchmark_jobs_immutable(self):
        from test_glm54 import config, output, resolved

        cfg = g.prefill_configs(config())[4096]
        job = dict(scenario=dict(model="glm54", config=cfg), knobs=dict(max_num_batched_tokens=8192),
                   judge=False, requests=[dict(prompt=[1, 2], max_tokens=4)], warmup=1, reps=1)
        worker, factory = Mock(), Mock()

        def create(options):
            args = options["engine_args"]
            runtime = resolved(args)
            if not args.get("speculative_config"):
                runtime.compilation_config.cudagraph_mode.name = "FULL_DECODE_ONLY"
            worker.engine.vllm_config = runtime
            return worker

        factory.side_effect = create
        worker.infer.side_effect = output
        worker.score.return_value = [0., 0., 0., 0.]
        clock = [0, 10000000, 11000000, 31000000, 32000000, 44000000]
        with patch.dict("sys.modules", {"hybridinfer": Mock(create=factory), "torch": Mock(__version__="test")}), \
                patch.object(fitness_worker.time, "perf_counter_ns", side_effect=clock * 2):
            original = deepcopy(job)
            measured = fitness_worker.run(job)
            self.assertEqual(original, job)
            self.assertEqual(measured["runtime"]["effective_budget"], 8192)
            self.assertEqual(measured["results"][0]["prefill_ms"], [10., 12.])
            self.assertEqual([c.args[0]["max_tokens"] for c in worker.infer.call_args_list], [1, 4, 1]*2)
            job.update(judge=True, knobs={}, requests=[dict(prompt=[1, 2], output=[9]*4)])
            original = deepcopy(job)
            self.assertEqual(fitness_worker.run(job)["results"], [[0.]*4])
            self.assertEqual(original, job)
            args = factory.call_args.args[0]["engine_args"]
            self.assertNotIn("speculative_config", args)
            self.assertEqual(args["logprobs_mode"], "raw_logprobs")
            worker.score.assert_called_once_with([1, 2], [9]*4)
            self.assertEqual(worker.close.call_count, 2)


class EvolutionTest(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.base = Path(td.name)
        self.plan = self.base / "plan.json"
        for checkout in ("engine", "judge"):
            path = self.base / checkout / "hybridinfer"
            path.mkdir(parents=True)
            (path / "fitness.py").write_text(checkout)
        for split, prompt in (("dev", [7]), ("holdout", [9])):
            (self.base / split).write_text(json.dumps([dict(prompt=prompt, max_tokens=3)]))
        self.cfg = dict(scenario=dict(model="local", device="cpu"),
                        fitness=dict(strategy="evoinfer", dev="dev", holdout="holdout", reps=2,
                                     reference=dict(name="frozen", cwd="judge")),
                        aa_pairs=3, pairs=3, baseline=self.task(1),
                        candidates=[self.task(2), self.task(3)])
        self.calls, self.fault = [], None
        for mock in (patch("hybridrsi.evoinfer._run", side_effect=self.run_arm),
                     patch("hybridrsi.evoinfer.time.monotonic", side_effect=count())):
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def task(i):
        return dict(name=f"chunk{i}", cwd="engine", knobs=dict(prefill_chunk=i))

    def run_arm(self, task, base, output, timeout):
        job = json.loads(Path(task["cmd"][-2]).read_text())
        self.calls.append((task["cwd"], job))
        rows = []
        if job["judge"]:
            self.assertEqual(task["cwd"], "judge")
            for row in job["requests"]:
                gap = 2. if self.fault == "wrong" and row["output"][0] != 1 else 0.
                rows.append([gap, 0.] if self.fault == "truncated" else [gap, 0., 0.])
        else:
            speed = job["knobs"]["prefill_chunk"]
            for item in job["requests"]:
                t = (1. + (.0 if self.fault == "duplicate" else len(self.calls) * .00001)) / speed
                for _ in range(job["reps"]):
                    rows.append(dict(input_digest=g._digest(item["prompt"]), output=[speed, 2, 3],
                                     packets=[[t, 1], [2*t, 1], [3*t, 1]],
                                     wall_ms=4*t, prefill_ms=[t, 2*t] if self.fault != "bracket" else [5., 5.]))
        moved = self.fault == "device" and len(self.calls) > 1
        return dict(runtime={}, torch="torch", visible="1" if moved else "0",
                    host="test", job=g._digest(job), results=rows)

    def execute(self, resume=False):
        self.plan.write_text(json.dumps(self.cfg))
        return optimize(self.plan, resume=resume)

    def test_chained_promotion_same_pair_inputs_and_frozen_judge(self):
        r = self.execute()
        self.assertEqual(r["recommendation"], "chunk3")
        self.assertEqual([d["parent"] for d in r["decisions"]], ["chunk1", "chunk2"])
        self.assertEqual(r["decisions"][0]["correctness"]["candidate"]["tokens"], 36)
        self.assertEqual(len(self.calls), 26)
        for group in (0, 13):
            for k in range(group, group+12, 2):
                self.assertEqual(self.calls[k][1]["requests"], self.calls[k+1][1]["requests"])
            self.assertTrue(self.calls[group+12][1]["judge"])
        self.cfg["candidates"].append(self.task(4))
        resumed = self.execute(True)
        self.assertEqual(resumed["resumed_from"], r["folder"])
        self.assertEqual(resumed["baseline"], "chunk3")
        self.assertEqual(resumed["recommendation"], "chunk4")
        self.assertEqual(len(self.calls), 39)
        (self.base / "judge/hybridinfer/fitness.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "protocol"):
            self.execute(True)

    def test_fail_closed(self):
        self.cfg["candidates"] = [self.task(2)]
        for self.fault in ("wrong", "truncated", "device", "duplicate", "bracket"):
            self.calls.clear()
            result = self.execute()
            self.assertEqual(result["recommendation"], "chunk1")
            expected = "rejected_correctness" if self.fault == "wrong" else "error"
            self.assertEqual(result["decisions"][0]["verdict"], expected)

    def test_reject_changed_scope_or_dropped_slo(self):
        original = deepcopy(self.cfg)
        self.cfg["gates"] = {"max_p95_ms": .1}
        self.assertEqual(self.execute()["decisions"][0]["verdict"], "rejected_slo")
        self.cfg = original
        self.cfg["fitness"]["holdout"] = "dev"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.execute()
        self.cfg["candidates"][0]["knobs"]["seed"] = 999
        with self.assertRaisesRegex(ValueError, "tuning"):
            self.execute()
