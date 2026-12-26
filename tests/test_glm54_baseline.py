"""Exercise both baseline controllers with CPU-only worker and allocator doubles."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hybridrsi import glm54 as g, glm54_baseline as b


def memory(i, peak=100):
    return dict(rank=i, pid=100+i, device=i, memory_allocated=20, memory_reserved=50,
                max_memory_allocated=peak+i, max_memory_reserved=peak+10+i)


def output(request, first=10, direct=False):
    prompt, m = request["prompt"], request["max_tokens"]
    packets = [[first + i, 1] for i in range(m)]
    if not direct:
        packets = [[first, 2]] + packets[2:]
    metrics = dict(packets=packets, ttft_ms=first, elapsed_ms=first+m, tpot_ms=1.,
                   token_gap_p95_ms=1., token_gap_p99_ms=1.)
    if direct:
        metrics.update(prefill_steps=(len(prompt)-1)//4096+1, prefill_chunk=4096,
                       decode_steps=m-1, cache_start=0, cached_tokens=0, cache_end=len(prompt)+m-1,
                       delivery_count=m, itl_samples=m-1, decode_rounds=m-1, itl_ms=1.,
                       itl_source="one_step_per_delivery", itl_estimated=False, tokens_per_round=1.,
                       itl_p95_ms=1., itl_p99_ms=1., itl_p50_ms=1., token_gap_p50_ms=1.)
    return dict(prompt_ids=prompt, token_ids=[7, 9, 8]+[1]*(m-3), hits=0,
                finish_reason="length", spec=None, metrics=metrics)


def config():
    return NS(model_config=NS(model="/model", dtype="torch.bfloat16", seed=54, quantization="ascend",
                              max_model_len=132096, enforce_eager=True),
              load_config=NS(load_format="auto"), compilation_config=NS(cudagraph_mode=NS(name="NONE")),
              speculative_config=None, profiler_config=NS(profiler=None),
              scheduler_config=NS(max_num_seqs=1, enable_chunked_prefill=True,
                                  max_num_batched_tokens=4096, max_num_scheduled_tokens=None),
              cache_config=NS(cache_dtype="bfloat16", block_size=128, enable_prefix_caching=False),
              parallel_config=NS(tensor_parallel_size=8, enable_expert_parallel=True, nnodes=1,
                                 pipeline_parallel_size=1, data_parallel_size=1,
                                 prefill_context_parallel_size=1, decode_context_parallel_size=1))


class BaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = dict(model_id="glm54-test", device="Ascend950DT", topology="single-tp8-ep8-pd-colocated",
                    engine_args=dict(model="/model", dtype="bfloat16", quantization="ascend", seed=54,
                                     tensor_parallel_size=8, enable_expert_parallel=True,
                                     kv_cache_dtype="bfloat16", block_size=128, enforce_eager=True))
        cls.cfg = g.prefill_configs(base)[4096]
        cls.suite = dict(synthetic=False, warmup=1, reps=3, cases=[
            dict(case=f"case-{n}", input_tokens=n, max_tokens=m, prompt=list(range(n))) for n, m in g.MATRIX
        ])
        cls.gate = dict(config_digest=g._digest(cls.cfg), accuracy_passed=True, token_parity_passed=True,
                        eos_ids=[9, 8], accuracy_report_sha256="a"*64, parity_report_sha256="b"*64)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.worker = Mock()
        self.worker.engine.vllm_config = config()
        self.factory = Mock(return_value=self.worker)
        for ctx in (patch.object(b, "os", NS(environ={}, getpid=os.getpid)), redirect_stdout(io.StringIO()),
                    patch.dict(sys.modules, {"hybridinfer": NS(create=self.factory)})):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def events(self):
        return [json.loads(line) for line in (self.out / "events.jsonl").read_text().splitlines()]

    def test_gate_and_fixed_contract(self):
        for change in (dict(accuracy_passed=1), dict(token_parity_passed=False),
                       dict(config_digest="f"*64), dict(eos_ids=[]), dict(eos_ids=[False]),
                       dict(accuracy_report_sha256="x"*64), dict(parity_report_sha256=None)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "gate"):
                b.run(self.cfg, self.suite, self.gate | change, "A", self.out)
        for change in (dict(reps=6), dict(warmup=2)):
            with self.assertRaises(ValueError):
                b.plan(self.cfg, self.suite | change, self.gate, "A")
        with patch.dict(b.os.environ, VLLM_TORCH_PROFILER_DIR="enabled"), self.assertRaisesRegex(ValueError, "profil"):
            b.plan(self.cfg, self.suite, self.gate, "A")
        opts = b.plan(self.cfg, self.suite | dict(reps=5), self.gate, "B")
        self.assertEqual((opts["moe_tp"], opts["measure_deliveries"]), ("off", True))
        self.assertNotIn("worker_extension_cls", opts["engine_args"])
        self.factory.assert_not_called()
        self.assertFalse(list(self.out.iterdir()))

    def test_stock_named_rpc_cold_warmup_and_no_overwrite(self):
        calls = []

        def rpc(method, *, args, timeout):
            self.assertEqual(method, "glm54_allocator")
            calls.append(args[0])
            return [memory(i, 1000 if len(calls) == 5 else 100) for i in reversed(range(8))]

        def infer(req):
            self.assertTrue(req["ignore_eos"])
            self.assertEqual(set(req), {"prompt", "max_tokens", "ignore_eos"})
            calls.append("infer")
            return output(req, 10 + calls.count("infer"))

        self.worker.engine.collective_rpc.side_effect = rpc
        self.worker.infer.side_effect = infer
        report = b.run(self.cfg, self.suite, self.gate, "A", self.out)
        self.assertEqual(self.factory.call_args.args[0]["engine_args"]["worker_extension_cls"], b.EXTENSION)
        self.assertNotIn("worker_extension_cls", self.cfg["engine_args"])
        self.assertEqual(calls, ["before_load", "ready"] + ["before_request", "infer", "after_request"]*16)
        self.worker.close.assert_called_once()
        self.assertEqual(len(report["results"]), 4)
        first = report["results"][0]
        self.assertTrue(first["warmup"]["cold"])
        self.assertFalse(report["results"][1]["warmup"]["cold"])
        self.assertEqual(first["warmup"]["ttft_ms"], 11)
        self.assertEqual((first["ttft_ms"], first["last_token_ms"], first["tpot_ms"]), (13, 2060, 1.))
        self.assertEqual((first["p95_ms"], first["p99_ms"]), (1., 1.))
        self.assertEqual(first["allocator_peaks"][-1]["max_memory_reserved"], 117)
        raw = [e for e in self.events() if e["kind"] == "request"]
        self.assertEqual(len(raw), 16)
        self.assertEqual(raw[0]["first_eos"], 1)
        self.assertEqual(raw[0]["result"]["token_ids"][:3], [7, 9, 8])
        self.assertEqual(raw[0]["result"]["metrics"]["packets"][0], [11, 2])
        self.assertEqual(raw[0]["memory"][0]["rank"], 0)
        self.assertEqual(raw[0]["memory"][0]["max_memory_allocated"], 1000)
        self.assertEqual(report["events_sha256"], sha256((self.out / "events.jsonl").read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            b.run(self.cfg, self.suite, self.gate, "A", self.out)
        self.factory.assert_called_once()
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), report)

    def test_direct_primary_and_cpu_group(self):
        rank = NS(primary=True, cfg=config(), chunk=4096, tp=NS(rank_in_group=0), kv_bytes=128,
                  pages=NS(layout=NS(count=1067)))
        self.worker.rank = rank
        self.worker.moe_tp.report.return_value = dict(mode="off")
        self.worker.measure_deliveries = True
        self.worker.infer.side_effect = lambda req: output(req, 10+self.worker.infer.call_count, True)

        def gather(tp, row):
            self.assertIs(tp, rank.tp)
            if row is None or isinstance(row, str):
                return [row] + [None]*7
            if "runtime" in row:
                return [dict(row, before=memory(i)) for i in range(8)]
            return [memory(i) for i in range(8)]

        with patch.dict(b.os.environ, WORLD_SIZE="8", LOCAL_WORLD_SIZE="8", LOCAL_RANK="0", RANK="0"), \
                patch.object(b, "_bind_direct", return_value=memory(0)), \
                patch.object(b, "_snapshot", return_value=memory(0)), patch.object(b.tp, "gather", gather):
            report = b.run(self.cfg, self.suite, self.gate, "B", self.out)
        self.assertEqual(len(report["startup"]["create_ms_by_process"]), 8)
        self.assertEqual(report["startup"]["runtime"]["allocation_chunk"], 4096)
        self.assertEqual(self.worker.infer.call_count, 16)
        self.assertNotIn("prefill_chunk", self.worker.infer.call_args.args[0])
        self.worker.close.assert_called_once()

    def test_direct_follower_stops_on_primary_rejection(self):
        with patch.object(b, "_memory"), patch.object(b.tp, "gather", side_effect=[
                [None]*8, ["token mismatch"] + [None]*7]):
            with self.assertRaisesRegex(RuntimeError, "token mismatch"):
                b.measure(self.worker, "B", self.suite, [9], None)
        self.worker.infer.assert_called_once_with(None)

    def test_telemetry_failure_retains_unverified_request(self):
        rows = [memory(i) for i in range(8)]
        self.worker.engine.collective_rpc.side_effect = [rows, rows, rows, RuntimeError("RPC lost")]
        self.worker.infer.side_effect = output
        with self.assertRaisesRegex(RuntimeError, "RPC lost"):
            b.run(self.cfg, self.suite, self.gate, "A", self.out)
        self.worker.close.assert_called_once()
        self.assertFalse((self.out / "summary.json").exists())
        incomplete, failure = self.events()[-2:]
        self.assertEqual(incomplete["kind"], "incomplete_request")
        self.assertEqual(len(incomplete["result"]["token_ids"]), 2048)
        self.assertEqual(failure["kind"], "failure")

    def test_failure_preserves_raw_evidence_without_summary(self):
        self.worker.engine.collective_rpc.return_value = [memory(i) for i in range(8)]

        def infer(req):
            result = output(req, 10+self.worker.infer.call_count)
            if self.worker.infer.call_count == 2:
                result["token_ids"][0] = 6
            return result

        self.worker.infer.side_effect = infer
        with self.assertRaisesRegex(ValueError, "first difference at index 0"):
            b.run(self.cfg, self.suite, self.gate, "A", self.out)
        self.worker.close.assert_called_once()
        self.assertFalse((self.out / "summary.json").exists())
        rows = self.events()
        self.assertEqual(rows[-1]["kind"], "failure")
        self.assertEqual(rows[-2]["result"]["token_ids"][0], 6)
        with self.assertRaises(FileExistsError):
            b.run(self.cfg, self.suite, self.gate, "A", self.out)

    def test_allocator_extension_and_incomplete_telemetry(self):
        npu = Mock()
        npu.current_device.return_value = 2
        npu.max_memory_allocated.return_value = 100
        npu.max_memory_reserved.return_value = 120
        ext = b.AllocatorExtension()
        ext.rank, ext.profiler = 2, None
        with patch.dict(sys.modules, torch=NS(npu=npu)):
            ext.init_worker_extension()
            self.assertEqual(ext.glm54_allocator("before_load")["max_memory_allocated"], 100)
            ext.glm54_allocator("before_request")
            self.assertEqual(ext.glm54_allocator("after_request")["max_memory_reserved"], 120)
            npu.reset_peak_memory_stats.assert_called_once_with(2)
            ext.profiler = object()
            with self.assertRaisesRegex(RuntimeError, "profiler"):
                ext.glm54_allocator("before_request")
        for rows in ([memory(i) for i in range(7)], [memory(0)]*8,
                     [memory(i, 0) for i in range(8)]):
            with self.assertRaises(RuntimeError):
                b._check_memory(rows)

    def test_no_fallback_and_no_duplicate_traces(self):
        item = self.suite["cases"][0]
        result = output(item)
        seen = set()
        b._sample("A", item, result, None, seen)
        with self.assertRaisesRegex(ValueError, "reused"):
            b._sample("A", item, result, None, seen)
        for diff in (dict(hits=1), dict(spec={}), dict(finish_reason="stop"),
                     dict(metrics=dict(result["metrics"], fallback_count=1))):
            with self.assertRaises(ValueError):
                b._sample("A", item, result | diff, None, set())
