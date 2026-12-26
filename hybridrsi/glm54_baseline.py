"""Record one fixed-length initial GLM-5.4 baseline after independent natural-stop review.

Run A as one controller, B under single-node torchrun with eight processes.
The external reviewer supplies the gate. This recorder neither scores nor promotes.
"""
import argparse
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

from . import glm54 as g, glm54_answers as answers, glm54_direct as direct, glm54_tp8 as tp


EXTENSION = "hybridrsi.glm54_baseline.AllocatorExtension"
PEAKS = ("max_memory_allocated", "max_memory_reserved")
METRICS = ("ttft_ms", "tpot_ms", "last_token_ms", "token_gap_p95_ms", "token_gap_p99_ms")


def plan(cfg, suite, gate, target):
    direct._validate(cfg, suite)
    args = cfg["engine_args"]
    if (args["max_num_batched_tokens"] != 4096 or suite["warmup"] != 1
            or not 3 <= suite["reps"] <= 5):
        raise ValueError("baseline requires 4096, one warmup and 3 to 5 measured repetitions")
    if (gate.get("accuracy_passed") is not True or gate.get("token_parity_passed") is not True
            or gate.get("config_digest") != g._digest(cfg) or not g._ids(gate.get("eos_ids"))
            or any(not isinstance(gate.get(key), str) or not re.fullmatch("[0-9A-Fa-f]{64}", gate[key])
                   for key in ("accuracy_report_sha256", "parity_report_sha256"))):
        raise ValueError("missing or inconsistent natural-stop accuracy and token parity gate")
    if ("worker_extension_cls" in args or "profiler_config" in args
            or any(os.environ.get(k, "").lower() not in ("", "0", "false", "off")
                   for k in ("VLLM_TORCH_PROFILER_DIR", "PROFILING_MODE", "PROFILING_OPTIONS",
                             "ASCEND_PROFILER_OUTPUT"))):
        raise ValueError("disable profiling and custom worker extensions for baseline timing")
    launch = answers.options(cfg, target)
    if target == "A":
        launch["engine_args"]["worker_extension_cls"] = EXTENSION
    return launch


def _snapshot(rank, reset=False):
    import torch
    npu = torch.npu
    device = npu.current_device()
    npu.synchronize(device)
    if reset:
        npu.reset_peak_memory_stats(device)
    return dict(rank=rank, device=device, pid=os.getpid(), wall_ns=time.time_ns(),
                memory_allocated=npu.memory_allocated(device), memory_reserved=npu.memory_reserved(device),
                max_memory_allocated=npu.max_memory_allocated(device),
                max_memory_reserved=npu.max_memory_reserved(device))


class AllocatorExtension:
    """vLLM injects this class on each stock worker. Only named RPCs are used."""

    def init_worker_extension(self):
        # The device is bound here, before model loading. vLLM's own memory
        # profiling during initialization may subsequently reset its counters.
        self._glm54_before_load = _snapshot(self.rank)

    def glm54_allocator(self, phase):
        if self.profiler is not None:
            raise RuntimeError("active worker profiler")
        if phase == "before_load":
            return self._glm54_before_load
        return _snapshot(self.rank, reset=phase == "before_request")


def _bind_direct(local):
    import torch
    import torch_npu  # noqa: F401
    from vllm_ascend.utils import bootstrap_custom_op_env
    bootstrap_custom_op_env(include_vendor_lib=True)
    torch.npu.set_device(local)
    return _snapshot(local)


def _check_memory(rows):
    if len(rows) != 8 or sorted(r["rank"] for r in rows) != list(range(8)):
        raise RuntimeError("missing TP8 allocator samples")
    for row in rows:
        if (row["device"] != row["rank"] or not g._int(row["pid"])
                or any(not g._int(row[key], 0) for key in ("memory_allocated", "memory_reserved", *PEAKS))
                or row["max_memory_allocated"] < row["memory_allocated"]
                or row["max_memory_reserved"] < row["memory_reserved"]):
            raise RuntimeError("invalid rank or allocator counters")
    return sorted(rows, key=lambda r: r["rank"])


def _memory(worker, target, phase):
    if target == "A":
        rows = worker.engine.collective_rpc("glm54_allocator", args=(phase,), timeout=180)
    else:
        group = worker.rank.tp
        rows = tp.gather(group, _snapshot(group.rank_in_group, reset=phase == "before_request"))
    return _check_memory(rows)


def _peaks(groups):
    return [dict(rank=i, **{k: max(rows[i][k] for rows in groups) for k in PEAKS}) for i in range(8)]


def _startup(worker, target, args, before_load, create_ms, identity):
    if target == "A":
        config = worker.engine.vllm_config
        live = g._runtime(worker, args)
        before = _memory(worker, target, "before_load")
        times = [create_ms]
    else:
        rank = worker.rank
        config = rank.cfg
        live = tp.resolved(rank, args, 4096)
        reports = tp.gather(rank.tp, dict(runtime=live, identity=identity, before=before_load, create_ms=create_ms,
                                         moe=worker.moe_tp.report()["mode"], measured=worker.measure_deliveries))
        if any(r["runtime"] != live or r["identity"] != identity
               or r["moe"] != "off" or r["measured"] is not True for r in reports):
            raise RuntimeError("inconsistent or optimized Direct ranks")
        before = _check_memory([r["before"] for r in reports])
        times = [r["create_ms"] for r in reports]
    if config.profiler_config is not None and config.profiler_config.profiler is not None:
        raise RuntimeError("resolved engine profiler is enabled")
    ready = _memory(worker, target, "ready")
    return dict(runtime=live, profiler=False, create_ms=max(times), create_ms_by_process=times,
                before_load=before, ready=ready, allocator_unit="bytes",
                startup_peak_scope="sampled allocator counters, subject to internal resets during initialization")


def _event(stream, kind, **data):
    print(json.dumps(dict(kind=kind, wall_ns=time.time_ns(), **data), allow_nan=False,
                     separators=(",", ":")), file=stream, flush=True)


@contextmanager
def _review(worker, target):
    """Finish host-side checks on all Direct ranks before another collective."""
    error = None
    try:
        yield
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # Never add this handshake inside worker.infer or after a failed device
        # collective. All participants must have reached the same host boundary.
        if target == "B":
            errors = tp.gather(worker.rank.tp, error)
            if error is None and any(errors):
                raise RuntimeError("Direct peer rejected the run: " + next(e for e in errors if e))


def _sample(target, item, result, expected, seen):
    if (result["finish_reason"] != "length" or result["spec"] is not None
            or result["metrics"].get("fallback_count", 0) != 0):
        raise ValueError("unexpected stop, speculation or fallback")
    if target == "B":
        # Includes g._sample plus checks on actual chunk, KV span and each delivery.
        if "cache_end" not in result["metrics"]:
            raise ValueError("missing Direct cache end")
        return direct._sample(result, item, 4096, expected, seen)
    direct._compare("token_ids", result["token_ids"], expected)
    sample = g._sample(result, item)
    trace = g._digest([[float(t), n] for t, n in sample["metrics"]["packets"] if n])
    if trace in seen:
        raise ValueError("reused delivery trace")
    seen.add(trace)
    return sample


def measure(worker, target, suite, eos_ids, stream):
    """One cold request is also the first shape's warmup. Only reps >= 0 are aggregated."""
    results, seen = [], set()
    for index, item in enumerate(suite["cases"]):
        expected, samples, memory, records = None, [], [], []
        for rep in range(-1, suite["reps"]):
            request = dict(prompt=item["prompt"].copy(), max_tokens=item["max_tokens"], ignore_eos=True)
            key = dict(case=item["case"], rep=rep, warmup=rep < 0, cold=index == 0 and rep < 0)
            before = _memory(worker, target, "before_request")
            with _review(worker, target):
                if stream is not None:
                    _event(stream, "before_request", **key, memory=before)
                    print("BEGIN", time.time_ns(), item["case"], rep, flush=True)
            start_ns = time.perf_counter_ns()
            result = worker.infer(request if stream is not None else None)
            elapsed = (time.perf_counter_ns() - start_ns) / 1e6
            try:
                after = _memory(worker, target, "after_request")
            except BaseException:
                if stream is not None:
                    _event(stream, "incomplete_request", **key, infer_wall_ms=elapsed, result=result)
                raise
            with _review(worker, target):
                if stream is None:
                    continue
                # Keep complete IDs and original (time, count) packets even on a
                # later validation failure. A packet can contain multiple tokens.
                first = next((i for i, token in enumerate(result["token_ids"]) if token in eos_ids), None)
                _event(stream, "request", **key, first_eos=first, infer_wall_ms=elapsed, memory=after, result=result)
                sample = _sample(target, item, result, expected, seen)
                if expected is None:
                    expected = result["token_ids"].copy()
                row = dict(**key, first_eos=first, infer_wall_ms=elapsed, output_digest=sample["output_digest"],
                           **{k: sample["metrics"][k] for k in METRICS})
                print("END", time.time_ns(), row, flush=True)
                records.append(row)
                if rep >= 0:
                    samples.append(sample)
                    memory.append(after)
        if stream is not None:
            results.append(dict(case=item["case"], input_tokens=item["input_tokens"], max_tokens=item["max_tokens"],
                                input_digest=samples[0]["input_digest"], output_digest=samples[0]["output_digest"],
                                warmup=records[0], samples=records[1:], allocator_peaks=_peaks(memory),
                                **g._aggregate(samples)))
    return results


def _local_rank(target):
    world = int(os.environ.get("WORLD_SIZE", 1))
    if target == "A":
        if world != 1 or "LOCAL_RANK" in os.environ:
            raise ValueError("run A with one controller outside torchrun")
        return 0
    local = int(os.environ.get("LOCAL_RANK", -1))
    if (world != 8 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8
            or not 0 <= local < 8 or int(os.environ.get("RANK", -1)) != local):
        raise ValueError("run B under single-node torchrun with eight ranks")
    return local


def run(cfg, suite, gate, target, out):
    opts = plan(cfg, suite, gate, target)
    local = _local_rank(target)
    identity = dict(schema="glm54_initial_baseline_v1", target=target, config_digest=g._digest(cfg),
                    suite_digest=g._digest(suite), gate_digest=g._digest(gate), timing_scope=g.SCOPE,
                    synthetic=suite["synthetic"], warmup=suite["warmup"], reps=suite["reps"],
                    eos_ids=gate["eos_ids"], first_eos_index_base=0, ignore_eos=True,
                    accuracy_report_sha256=gate["accuracy_report_sha256"],
                    parity_report_sha256=gate["parity_report_sha256"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError("choose a new directory for a new baseline")
    g._write(out / f"launch-{local}.json", dict(**identity, options=opts, pid=os.getpid(), wall_ns=time.time_ns()))
    events = out / "events.jsonl"
    with (events.open("x", encoding="utf-8") if local == 0 else nullcontext()) as stream:
        try:
            if stream is not None:
                _event(stream, "launch", **identity)
            from hybridinfer import create
            before = _bind_direct(local) if target == "B" else None
            start = time.perf_counter_ns()
            worker = create(opts)
            try:
                elapsed = (time.perf_counter_ns() - start) / 1e6
                if target == "B" and worker.rank.primary != (local == 0):
                    raise RuntimeError("unexpected Direct primary")
                startup = _startup(worker, target, cfg["engine_args"], before, elapsed, g._digest(identity))
                with _review(worker, target):
                    if stream is not None:
                        g._write(out / "runtime.json", startup)
                        _event(stream, "initialized", **startup)
                results = measure(worker, target, suite, gate["eos_ids"], stream)
            finally:
                worker.close()
            if stream is not None:
                _event(stream, "closed")
        except BaseException as exc:
            if stream is not None:
                _event(stream, "failure", error=f"{type(exc).__name__}: {exc}")
            raise
    if local == 0:
        report = dict(**identity, startup=startup, results=results,
                      events_sha256=sha256(events.read_bytes()).hexdigest())
        g._write(out / "summary.json", report)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("A", "B"), required=True)
    for name in ("config", "cases", "gate", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    run(g._read(args.config), g._read(args.cases), g._read(args.gate), args.target, args.out)


if __name__ == "__main__":
    main()
