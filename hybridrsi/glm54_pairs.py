"""Audit alternating GLM-5.4 reports. Latency only, never promote a candidate."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from statistics import median

from . import glm54 as g


METRICS = ("last_token_ms", "ttft_ms", "tpot_ms", "p95_ms")
MIN_GAIN = 0.02
MAX_RATIO = 1.05


def _expect(data, **fields):
    for key, expected in fields.items():
        if key not in data or g._digest(data[key]) != g._digest(expected):
            raise ValueError(f"missing or inconsistent {key}")


def _control(a, b):
    for cfg in (a, b):
        g._validate_config(cfg)
    expected = deepcopy(a)
    left, right = expected["engine_args"], b["engine_args"]
    if left["max_num_batched_tokens"] != right["max_num_batched_tokens"]:
        if left["max_num_batched_tokens"] != 4096 or right["max_num_batched_tokens"] not in (8192, 16384):
            raise ValueError("expected 4096 vs 8192 or 16384")
        control = "max_num_batched_tokens"
        left[control] = right[control]
    else:
        _expect(left, enforce_eager=False)
        _expect(left.get("compilation_config") or {}, cudagraph_mode="FULL_DECODE_ONLY")
        spec = left.get("speculative_config") or {}
        _expect(spec, method="mtp", num_speculative_tokens=1, enforce_eager=True)
        spec["enforce_eager"] = False
        control = "speculative_config.enforce_eager"
    if g._digest(expected) != g._digest(b):
        raise ValueError(f"only {control} may change between A and B")
    return control


def _runtime(runtime, args):
    budget = args["max_num_batched_tokens"]
    fields = ("dtype", "seed", "quantization", "max_model_len", "kv_cache_dtype",
              "enable_prefix_caching", "enable_expert_parallel", "max_num_seqs",
              "enable_chunked_prefill", "max_num_batched_tokens", *g.PARALLEL)
    _expect(runtime, **{key: args.get(key, 1) for key in fields}, effective_budget=budget)
    if not g._int(runtime.get("block_size")):
        raise ValueError("missing block size")
    if "block_size" in args:
        _expect(runtime, block_size=args["block_size"])
    _expect(runtime, **g._execution(args))


def _row(row, item, reps, golden, mtp):
    n, m = item["input_tokens"], item["max_tokens"]
    verified = golden is not None
    _expect(row, case=item["case"], batch_size=1, timing_scope=g.SCOPE, input_tokens=n,
            length=n, max_tokens=m, checked_tokens=m*reps, tokens=(m-1)*reps,
            stable=True, comparable=True, prefix_hits=[0]*reps, prefix_hit_rate=0.0,
            passed=verified, accuracy=1 if verified else None)
    ids = {k: row[k] for k in ("input_digest", "output_digest")}
    if any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in ids.values()):
        raise ValueError("invalid token digest")
    if verified:
        _expect(golden, **ids)
    if isinstance(item["prompt"], list):
        _expect(ids, input_digest=g._digest(item["prompt"]))
    if not isinstance(row["samples"], list) or len(row["samples"]) != reps:
        raise ValueError("incorrect number of samples")
    measured = []
    for sample in row["samples"]:
        _expect(sample, **ids, length=n, max_tokens=m, hits=0)
        g._check_spec(sample["spec"], mtp, m)
        metrics = sample["metrics"]
        timing = g._timing(metrics, m)
        _expect(metrics, **{k: timing[k] for k in
                           ("ttft_ms", "last_token_ms", "tpot_ms", "token_gap_p95_ms", "token_gap_p99_ms")})
        measured.append(timing)
    stats = {k: median(x[k] for x in measured) for k in METRICS[:3]}
    for key in ("p95_ms", "p99_ms"):
        stats[key] = max(x["token_gap_" + key] for x in measured)
    _expect(row, **stats)
    return stats


def _report(report, cfg, suite, ref, seen):
    args = cfg["engine_args"]
    verified = ref is not None
    _expect(report, **g._identity(cfg, suite), config_digest=g._digest(cfg),
            kind="verified" if verified else "observation", reference_ready=not verified,
            passed=verified, accuracy=1 if verified else None,
            max_num_batched_tokens=args["max_num_batched_tokens"],
            draft_enforce_eager=(args.get("speculative_config") or {}).get("enforce_eager"))
    _expect(report, evidence_digest=g._digest({k: v for k, v in report.items() if k != "evidence_digest"}))
    _runtime(report["runtime"], args)
    if verified:
        _expect(report, reference_digest=g._digest(ref))
        if g._digest(g._runtime_identity(report["runtime"])) != g._digest(g._runtime_identity(ref["runtime"])):
            raise ValueError("resolved runtime changed")
    elif "reference_digest" in report:
        raise ValueError("reference cannot itself have a reference")
    rows = report["results"]
    if not isinstance(rows, list) or len(rows) != len(g.MATRIX):
        raise ValueError("expected four ordered cases")
    mtp = bool(args.get("speculative_config"))
    values = [_row(row, suite["cases"][i], suite["reps"], ref["results"][i] if verified else None, mtp)
              for i, row in enumerate(rows)]
    # Exclude file names and optional metadata so renamed copies cannot supply independent pairs.
    # Compare token delivery times, ignoring empty packets and packet splits at the same instant.
    packets = g._digest([[[float(t) for t, n in s["metrics"]["packets"] for _ in range(n)]
                          for s in row["samples"]] for row in rows])
    if packets in seen:
        raise ValueError("reused delivery trace")
    seen.add(packets)
    return values


def _score(pairs, cases):
    results, failures = [], []
    for i, item in enumerate(cases):
        ratios = {k: [b[i][k] / a[i][k] for a, b in pairs] for k in METRICS}
        if any(not math.isfinite(x) or x <= 0 for values in ratios.values() for x in values):
            raise ValueError("invalid latency ratio")
        medians = {k: median(values) for k, values in ratios.items()}
        failures.extend(f"{item['case']}/{k}" for k in METRICS if medians[k] > MAX_RATIO)
        results.append(dict(case=item["case"], ratios=ratios, median_ratios=medians))
    mean_ratio = math.fsum(row["median_ratios"]["last_token_ms"] for row in results) / len(results)
    if mean_ratio > 1 - MIN_GAIN:
        failures.append("equal_weight_last_token_gain")
    return dict(latency_passed=not failures, manual_review_required=True,
                min_gain=MIN_GAIN, max_ratio=MAX_RATIO, equal_weight_last_token_gain=1-mean_ratio,
                failures=failures, cases=results)


def evaluate(config_a, config_b, suite, reference, pairs):
    """Each tuple contains two raw reports in declared execution order."""
    if len(pairs) < 3 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("expected at least three pairs in AB, BA, AB, ... order")
    control = _control(config_a, config_b)
    g._validate_suite(suite)
    seen = set()
    _report(reference, config_a, suite, None, seen)
    measurements, runs = [], []
    for i, pair in enumerate(pairs):
        order = "BA" if i % 2 else "AB"
        a, b = pair[::-1] if i % 2 else pair
        measurements.append((_report(a, config_a, suite, reference, seen),
                             _report(b, config_b, suite, reference, seen)))
        runs.append(dict(order=order, evidence_digests=[x["evidence_digest"] for x in pair]))
    return dict(**_score(measurements, suite["cases"]), control=control, pairs=runs,
                config_a_digest=g._digest(config_a), config_b_digest=g._digest(config_b),
                suite_digest=g._digest(suite), reference_digest=g._digest(reference))


def _read(path):
    def unique(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError(f"duplicate JSON key in {path}")
        return obj

    value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config-a", "config-b", "cases", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", required=True,
                        metavar=("FIRST", "SECOND"), help="repeat in execution order AB, BA, AB, ...")
    a = parser.parse_args(argv)
    try:
        reports = [tuple(_read(path) for path in pair) for pair in a.pair]
        result = evaluate(_read(a.config_a), _read(a.config_b), _read(a.cases), _read(a.reference), reports)
        g._write(a.output, result)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"latency_passed={result['latency_passed']} manual_review_required=true output={a.output}")
    if not result["latency_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
