"""Record and replay Direct TP8 runs. This command never promotes a candidate."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import time

from . import glm54 as g, glm54_pairs as gate


SCHEMA = "glm54_direct_tp8_v1"


def _validate(cfg, suite):
    g._validate_config(cfg)
    args = cfg["engine_args"]
    gate._expect(cfg, device="Ascend950DT", topology="single-tp8-ep8-pd-colocated")
    gate._expect(args, seed=54, tensor_parallel_size=8, enable_expert_parallel=True,
                 quantization="ascend", enforce_eager=True)
    if (args.get("speculative_config") is not None or args["max_num_batched_tokens"] not in g.BUDGETS
            or any(args.get(key, 1) != 1 for key in g.PARALLEL if key != "tensor_parallel_size")):
        raise ValueError("expected single-node Direct TP8, no speculation, fixed prefill budget")
    g._validate_suite(suite)
    if ("synthetic" not in suite or any(not isinstance(c["prompt"], list) for c in suite["cases"])
            or (not suite["synthetic"] and "seed" in suite)):
        raise ValueError("declare synthetic, use fixed token IDs and omit generator seed for real inputs")
    if not suite["synthetic"] and any(
            c["prompt"] == generated["prompt"]
            for c, generated in zip(suite["cases"], g.synthetic_suite()["cases"])):
        raise ValueError("default synthetic input relabeled as real")


def requests(suite, *, prefill_chunk=None):
    """All ranks iterate in the same order. Negative repetition numbers are warmups."""
    for item in suite["cases"]:
        for rep in range(-suite["warmup"], suite["reps"]):
            req = dict(prompt=item["prompt"].copy(), max_tokens=item["max_tokens"], ignore_eos=True)
            if prefill_chunk is not None:
                req["prefill_chunk"] = prefill_chunk
            yield item["case"], rep, req


def _line(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


class Recorder:
    """Rank zero only. Flush after each inference, outside the delivery timer."""

    def __init__(self, path, cfg, suite, *, runtime=None, provenance=None, switches=None, reference=None):
        _validate(cfg, suite)
        self.path = Path(path)
        self.header = dict(kind="header", schema=SCHEMA, timing_scope=g.SCOPE, pid=os.getpid(),
                           config_digest=g._digest(cfg), suite_digest=g._digest(suite),
                           reference_sha256=None if reference is None else sha256(Path(reference).read_bytes()).hexdigest(),
                           runtime=runtime, provenance=provenance, switches={} if switches is None else switches)

    def __enter__(self):
        data = _line(dict(self.header, started_ns=time.time_ns()))
        self.initial_metadata = g._digest(self.header)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("xb")
        try:
            self.stream.write(data)
            self.stream.flush()
        except BaseException:
            self.stream.close()
            raise
        self.digest = sha256(data)
        return self

    def add(self, case, rep, result):
        # Keep original IDs for exact replay and locating the first differing token.
        raw = {key: value for key, value in result.items() if key != "text"}
        data = _line(dict(kind="request", case=case, rep=rep, result=raw))
        self.stream.write(data)
        self.stream.flush()
        self.digest.update(data)

    def __exit__(self, exc_type, exc, tb):
        with self.stream:
            error = None if exc_type is None else exc_type.__name__
            if error is None and self.initial_metadata != g._digest(self.header):
                error = "metadata changed during inference"
            end = dict(kind="end", stopped_ns=time.time_ns(), error=error)
            self.digest.update(_line(end))
            self.stream.write(_line(dict(end, evidence_digest=self.digest.hexdigest())))


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def _evidence(head, cfg):
    args = cfg["engine_args"]
    runtime, provenance, switches = head["runtime"], head["provenance"], head["switches"]
    if not isinstance(switches, dict) or any(not k.strip() or type(v) is not bool for k, v in switches.items()):
        raise ValueError("expected named boolean switches")
    if runtime is not None:
        gate._runtime(runtime, args)
    if provenance is not None:
        for key in ("source_sha256", "stack_sha256", "weights_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", provenance.get(key, "")):
                raise ValueError(f"invalid {key}")
        devices = provenance.get("device_ids")
        if (not isinstance(devices, list) or len(devices) != 8
                or not all(g._int(i, 0) for i in devices) or len(set(devices)) != 8):
            raise ValueError("expected eight distinct device IDs in rank order")
        gate._expect(provenance, rank_chunks=[args["max_num_batched_tokens"]] * 8,
                     profiler=False, layer_sync=False, fallback_count=0)
    return g._digest(dict(runtime=None if runtime is None else g._runtime_identity(runtime),
                          provenance=None if provenance is None else
                          {k: v for k, v in provenance.items() if k != "rank_chunks"}))


def _compare(key, actual, expected):
    if not g._ids(actual):
        raise ValueError(f"missing or invalid {key}")
    if expected is not None and actual != expected:
        first = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                     min(len(actual), len(expected)))
        raise ValueError(f"{key} first difference at index {first} (zero based)")


def _sample(result, item, budget, golden, seen):
    _compare("prompt_ids", result["prompt_ids"], item["prompt"])
    _compare("token_ids", result["token_ids"], golden)
    gate._expect(result, finish_reason="length", spec=None)
    n, m = item["input_tokens"], item["max_tokens"]
    g._check_spec(result["spec"], False, m)
    sample = g._sample(result, item)
    raw, timing = result["metrics"], sample["metrics"]
    gate._expect(raw, prefill_steps=(n - 1) // budget + 1, prefill_chunk=budget, decode_steps=m-1,
                 cache_start=0, cached_tokens=0, delivery_count=m, itl_samples=m-1,
                 decode_rounds=m-1, itl_source="one_step_per_delivery", itl_estimated=False,
                 tokens_per_round=1.0)
    if "cache_end" in raw:
        gate._expect(raw, cache_end=n+m-1)
    if "fallback_count" in raw:
        gate._expect(raw, fallback_count=0)
    if any(count != 1 for _, count in raw["packets"]):
        raise ValueError("Direct must deliver one token per packet")
    stamps = [float(t) for t, _ in raw["packets"]]
    trace = g._digest(stamps)
    if trace in seen:
        raise ValueError("reused delivery trace")
    seen.add(trace)
    # delivery_stats computes gaps before ns -> ms conversion. Replay subtracts
    # relative ms stamps, so use the same floating point tolerance as g._timing.
    gaps = sorted(b-a for a, b in zip(stamps, stamps[1:]))
    for key in ("ttft_ms", "elapsed_ms", "tpot_ms", "token_gap_p95_ms", "token_gap_p99_ms"):
        if key not in raw:
            raise ValueError(f"missing {key}")
    checks = dict(itl_ms=timing["tpot_ms"], itl_p95_ms=timing["token_gap_p95_ms"],
                  itl_p99_ms=timing["token_gap_p99_ms"], itl_p50_ms=gaps[(m-2)//2],
                  token_gap_p50_ms=gaps[(m-2)//2])
    for key, value in checks.items():
        if not g._finite(raw.get(key)) or not math.isclose(raw[key], value, abs_tol=1e-6):
            raise ValueError(f"inconsistent {key}")
    return sample


def _run(path, cfg, suite, reference, golden, seen):
    """Replay one process in order. Retain one complete output per reference case."""
    digest, file_hash = sha256(), sha256()
    rows = []
    with Path(path).open("rb") as stream:
        def read():
            line = stream.readline()
            if not line:
                raise ValueError("incomplete recording")
            entry = json.loads(line, object_pairs_hook=_unique)
            if not isinstance(entry, dict):
                raise ValueError("expected a JSON object")
            file_hash.update(line)
            if entry.get("kind") == "end":
                digest.update(_line({k: v for k, v in entry.items() if k != "evidence_digest"}))
                gate._expect(entry, evidence_digest=digest.hexdigest())
                if entry["error"] is not None:
                    raise ValueError(f"recording error: {entry['error']}")
            else:
                digest.update(line)
            return entry

        head = read()
        gate._expect(head, kind="header", schema=SCHEMA, timing_scope=g.SCOPE,
                     reference_sha256=reference, config_digest=g._digest(cfg), suite_digest=g._digest(suite))
        identity = _evidence(head, cfg)
        budget = cfg["engine_args"]["max_num_batched_tokens"]
        for item in suite["cases"]:
            name, samples = item["case"], []
            for rep in range(-suite["warmup"], suite["reps"]):
                try:
                    row = read()
                    gate._expect(row, kind="request", case=name, rep=rep)
                    result = row["result"]
                    sample = _sample(result, item, budget, golden.get(name), seen)
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
                    raise ValueError(f"{name} rep {rep}: {exc}") from exc
                if reference is None:
                    golden.setdefault(name, result["token_ids"])
                if rep >= 0:
                    samples.append(sample)
            rows.append(dict(case=name, input_digest=sample["input_digest"], output_digest=sample["output_digest"],
                             **g._aggregate(samples)))
        end = read()
        gate._expect(end, kind="end")
        if stream.read(1):
            raise ValueError("extra data after recording")
    if (not g._int(head["pid"]) or not g._int(head["started_ns"])
            or not g._int(end["stopped_ns"], head["started_ns"]+1)):
        raise ValueError("invalid process metadata")
    return dict(pid=head["pid"], started_ns=head["started_ns"], stopped_ns=end["stopped_ns"],
                sha256=file_hash.hexdigest(), identity=identity, switches=head["switches"],
                config_digest=head["config_digest"], results=rows,
                missing=[k for k in ("runtime", "provenance") if head[k] is None])


def _control(a, b, left, right):
    if g._digest(a) != g._digest(b):
        if left != right:
            raise ValueError("cannot change both budget and switches")
        return gate._control(a, b)
    changed = [k for k in left if left[k] != right.get(k)]
    if set(left) != set(right) or len(changed) != 1 or left[changed[0]]:
        raise ValueError("expected exactly one switch from false to true")
    return "switches." + changed[0]


def evaluate(config_a, suite, reference, config_b=None, pairs=()):
    """Use paths to raw JSONL files, with each pair in actual execution order."""
    _validate(config_a, suite)
    golden, seen = {}, set()
    ref = _run(reference, config_a, suite, None, golden, seen)
    blockers = ref["missing"] + (["synthetic"] if suite["synthetic"] else [])
    report = dict(schema=SCHEMA, timing_scope=g.SCOPE, suite_digest=g._digest(suite),
                  manual_review_required=True, reference=ref, diagnostic_only=bool(blockers),
                  blockers=blockers, warmup=suite["warmup"], reps=suite["reps"])
    if config_b is None and not pairs:
        return dict(report, kind="observation")
    if config_b is None or len(pairs) < 3 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("supply config B and at least three alternating pairs")
    _validate(config_b, suite)
    pids, previous = {ref["pid"]}, ref["stopped_ns"]
    switches, runs, measurements = {"A": ref["switches"]}, [], []
    for i, pair in enumerate(pairs):
        order, arms = ("BA" if i % 2 else "AB"), {}
        for side, path in zip(order, pair):
            cfg = config_a if side == "A" else config_b
            try:
                run = _run(path, cfg, suite, ref["sha256"], golden, seen)
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
                raise ValueError(f"pair {i+1} {side}: {exc}") from exc
            if run["pid"] in pids or run["started_ns"] <= previous:
                raise ValueError("expected independent non-overlapping processes in execution order")
            pids.add(run["pid"])
            previous = run["stopped_ns"]
            gate._expect(run, identity=ref["identity"], switches=switches.setdefault(side, run["switches"]))
            arms[side] = run
        control = _control(config_a, config_b, switches["A"], switches["B"])
        runs.append(dict(order=order, **arms))
        measurements.append((arms["A"]["results"], arms["B"]["results"]))
    scores = gate._score(measurements, suite["cases"])
    scores["thresholds_met"] = scores["latency_passed"]
    scores["latency_passed"] = scores["thresholds_met"] and not blockers
    return dict(report, kind="pairs", control=control, pairs=runs, **scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config-a", "cases", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--config-b", type=Path)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", default=[])
    a = parser.parse_args(argv)
    try:
        report = evaluate(gate._read(a.config_a), gate._read(a.cases), a.reference,
                          gate._read(a.config_b) if a.config_b else None, a.pair)
        g._write(a.output, report)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"{report['kind']} diagnostic_only={report['diagnostic_only']} "
          f"manual_review_required=true output={a.output}")
    if report.get("latency_passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
