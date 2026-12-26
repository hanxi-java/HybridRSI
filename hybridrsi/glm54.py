"""Measure GLM-5.4 mixed prefill/decode, one engine and one request at a time."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
from statistics import median

from .experiment import load_metrics


SCOPE = "glm54_b1_host_nonempty_packets_max_request_gap_p95_v3"
MATRIX = ((4096, 2048), (16384, 1024), (65536, 1024), (131072, 1024))
BUDGETS = (4096, 8192, 16384)
CONTEXT = max(n + m for n, m in MATRIX)
PARALLEL = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size", "nnodes")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _int(value, minimum=1):
    return type(value) is int and value >= minimum


def _ids(value):
    return isinstance(value, list) and bool(value) and all(_int(t, 0) for t in value)


def _known(value):
    return (isinstance(value, str) and value.strip().lower() not in
            {"", "auto", "unknown", "none", "null", "n/a", "tbd"}
            and "REPLACE_" not in value.upper())


def synthetic_suite(seed=54):
    """Ordinary text token IDs, independent prompts from one reproducible stream."""
    if not _int(seed, 0):
        raise ValueError("seed must be a nonnegative integer")
    rng = Random(seed)
    return dict(synthetic=True, seed=seed, warmup=1, reps=3, cases=[
        dict(case=f"b1-{n}-{m}", input_tokens=n, max_tokens=m,
             prompt=[rng.randrange(1000, 32000) for _ in range(n)])
        for n, m in MATRIX
    ])


def _weight_format(value):
    if value not in ("auto", "safetensors", "pt", "sharded_state", "npcache"):
        raise ValueError("only real checkpoint loaders are allowed")
    return value


def _execution(args):
    """Mirror the HybridInfer controller defaults before comparing the resolved engine."""
    graph = args.get("compilation_config") or {}
    eager = args.get("enforce_eager", not graph)
    if not isinstance(graph, dict) or type(eager) is not bool:
        raise ValueError("declare a compilation_config object and boolean enforce_eager")
    target = graph.get("cudagraph_mode", "NONE" if eager else None)
    if target != ("NONE" if eager else "FULL_DECODE_ONLY"):
        raise ValueError("declare the target graph mode explicitly for graph runs")
    fmt = _weight_format(args.get("load_format", "auto"))
    spec = args.get("speculative_config")
    controls = dict(load_format=fmt, enforce_eager=eager, target_mode=target, spec_method=None,
                    num_speculative_tokens=None, draft_enforce_eager=None, draft_load_format=None)
    if spec is None:
        return controls
    if (not isinstance(spec, dict) or eager or spec.get("method") != "mtp"
            or type(spec.get("num_speculative_tokens")) is not int or spec["num_speculative_tokens"] != 1
            or type(spec.get("enforce_eager")) is not bool
            or spec.get("rejection_sample_method", "standard") != "standard"
            or spec.get("draft_sample_method", "greedy") != "greedy"
            or any(spec.get(k) is not None for k in ("synthetic_acceptance_rates",
                   "synthetic_acceptance_length", "num_speculative_tokens_per_batch_size"))):
        raise ValueError("expected real greedy MTP1 with FULL_DECODE_ONLY and explicit draft enforce_eager")
    draft = spec.get("draft_load_config")
    if draft is not None and not isinstance(draft, dict):
        raise ValueError("invalid draft_load_config")
    draft_fmt = fmt if draft is None else _weight_format(draft.get("load_format", "auto"))
    return dict(controls, spec_method="mtp", num_speculative_tokens=1,
                draft_enforce_eager=spec["enforce_eager"], draft_load_format=draft_fmt)


def _validate_config(cfg):
    args = cfg.get("engine_args")
    if (not isinstance(args, dict)
            or not all(_known(cfg.get(k)) for k in ("model_id", "device", "topology"))
            or not all(_known(args.get(k)) for k in ("model", "dtype", "kv_cache_dtype"))
            or "quantization" not in args
            or (args["quantization"] is not None and not _known(args["quantization"]))
            or not _int(args.get("seed"), 0) or args["seed"] >= 2**32):
        raise ValueError("declare model_id, device, topology, model, dtype, quantization, kv_cache_dtype and seed")
    if (not _int(args.get("tensor_parallel_size"))
            or not all(_int(args.get(k, 1)) for k in PARALLEL)
            or args.get("data_parallel_size", 1) != 1 or args.get("pipeline_parallel_size", 1) != 1
            or args["tensor_parallel_size"] % args.get("nnodes", 1)
            or type(args.get("enable_expert_parallel")) is not bool):
        raise ValueError("declare TP and EP, use DP=PP=1 and a valid node count")
    if (args.get("enable_prefix_caching") is not False or args.get("kv_transfer_config") is not None
            or args.get("enable_chunked_prefill") is not True or type(args.get("max_num_seqs")) is not int
            or args["max_num_seqs"] != 1 or not _int(args.get("max_model_len"), CONTEXT)
            or not _int(args.get("max_num_batched_tokens")) or "max_num_scheduled_tokens" in args):
        raise ValueError(f"expected B1, no prefix cache/transfer, chunked prefill, context >= {CONTEXT} "
                         "and only max_num_batched_tokens as the budget")
    _execution(args)
    for value in (cfg["model_id"], args["model"], args.get("model_weights"),
                  (args.get("speculative_config") or {}).get("model")):
        if value and (not _known(value) or re.search(
                r"(^|[^a-z0-9])(fake|dummy|random|mock|synthetic)([^a-z0-9]|$)", value, re.I)):
            raise ValueError("expected a real model checkpoint")


def prefill_configs(cfg):
    """Return three independent configurations differing only in the batch budget."""
    variants = {}
    for budget in BUDGETS:
        variant = deepcopy(cfg)
        args = variant.get("engine_args")
        if not isinstance(args, dict):
            raise ValueError("expected engine_args")
        args.setdefault("max_model_len", CONTEXT)
        args.setdefault("max_num_seqs", 1)
        args.setdefault("enable_prefix_caching", False)
        args.setdefault("enable_chunked_prefill", True)
        args["max_num_batched_tokens"] = budget
        _validate_config(variant)
        variants[budget] = variant
    return variants


def _validate_suite(suite):
    if (not _int(suite.get("warmup")) or not _int(suite.get("reps"), 3)
            or "max_tokens" in suite or type(suite.get("synthetic", False)) is not bool
            or not isinstance(suite.get("cases"), list) or len(suite["cases"]) != len(MATRIX)):
        raise ValueError("expected four B1 cases, per-case lengths, warmup >= 1 and reps >= 3")
    names = set()
    generated = synthetic_suite(suite.get("seed"))["cases"] if suite.get("synthetic") else None
    for i, (item, (n, m)) in enumerate(zip(suite["cases"], MATRIX)):
        name, prompt = item.get("case"), item.get("prompt")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("expected distinct, nonempty case names")
        names.add(name)
        if (not _int(item.get("input_tokens")) or not _int(item.get("max_tokens"))
                or (item["input_tokens"], item["max_tokens"]) != (n, m)):
            raise ValueError(f"{name}: expected input_tokens={n}, max_tokens={m}")
        if not ((isinstance(prompt, str) and prompt.strip()) or (_ids(prompt) and len(prompt) == n)):
            raise ValueError(f"{name}: expected text or exactly {n} token IDs")
        if generated and prompt != generated[i]["prompt"]:
            raise ValueError(f"{name}: synthetic prompt differs from generator seed")


def _runtime(worker, args):
    """Check the resolved scheduler, precision and topology before warmup."""
    try:
        config = worker.engine.vllm_config
        model, parallel = config.model_config, config.parallel_config
        scheduler, cache = config.scheduler_config, config.cache_config
        effective = dict(model=model.model, dtype=str(model.dtype).removeprefix("torch."),
                         quantization=model.quantization, seed=model.seed,
                         max_model_len=model.max_model_len, kv_cache_dtype=cache.cache_dtype,
                         enable_prefix_caching=cache.enable_prefix_caching,
                         enable_expert_parallel=parallel.enable_expert_parallel,
                         max_num_seqs=scheduler.max_num_seqs,
                         enable_chunked_prefill=scheduler.enable_chunked_prefill,
                         max_num_batched_tokens=scheduler.max_num_batched_tokens,
                         **{k: getattr(parallel, k) for k in PARALLEL})
        scheduled = scheduler.max_num_scheduled_tokens
        block = cache.block_size
        mode = config.compilation_config.cudagraph_mode
        spec = config.speculative_config
        fmt = _weight_format(config.load_config.load_format)
        draft = getattr(spec, "draft_load_config", None)
        execution = dict(load_format=fmt, enforce_eager=model.enforce_eager,
                         target_mode=getattr(mode, "name", mode),
                         spec_method=spec.method if spec is not None else None,
                         num_speculative_tokens=spec.num_speculative_tokens if spec is not None else None,
                         draft_enforce_eager=spec.enforce_eager if spec is not None else None,
                         draft_load_format=None if spec is None else
                         (fmt if draft is None else _weight_format(draft.load_format)))
        if (_digest(execution) != _digest(_execution(args))
                or getattr(model, "model_weights", "") != args.get("model_weights", "")
                or getattr(spec, "rejection_sample_method", "standard") != "standard"
                or getattr(spec, "draft_sample_method", "greedy") != "greedy"
                or any(getattr(spec, k, None) is not None for k in
                       ("synthetic_acceptance_rates", "synthetic_acceptance_length",
                        "num_speculative_tokens_per_batch_size"))):
            raise ValueError("engine changed weights, MTP or graph configuration")
    except AttributeError as exc:
        raise ValueError("missing resolved engine configuration") from exc
    for key, value in effective.items():
        expected = args.get(key, 1)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"engine changed {key}")
    budget = effective["max_num_batched_tokens"]
    if scheduled is not None and (not _int(scheduled) or scheduled != budget):
        raise ValueError("resolved scheduling budget differs from max_num_batched_tokens")
    if not _int(block) or block != args.get("block_size", block):
        raise ValueError("invalid or changed cache block size")
    effective.pop("model")  # The checkpoint path is hashed in the experiment identity.
    return dict(**effective, **execution, block_size=block,
                effective_budget=budget if scheduled is None else scheduled)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _timing(metrics, tokens):
    packets = metrics.get("packets")
    if not isinstance(packets, list) or not packets:
        raise ValueError("missing delivery packets")
    stamps = []
    previous = 0
    for packet in packets:
        if (not isinstance(packet, (tuple, list)) or len(packet) != 2 or not _finite(packet[0])
                or packet[0] < previous or not _int(packet[1], 0) or packet[1] > tokens - len(stamps)):
            raise ValueError("invalid delivery packet")
        previous = packet[0]
        stamps.extend([previous] * packet[1])
    if len(stamps) != tokens:
        raise ValueError("packet token count differs from output")
    elapsed = metrics.get("elapsed_ms", previous)
    if not _finite(elapsed) or elapsed < previous:
        raise ValueError("elapsed time precedes the last packet")
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:]))
    timings = dict(ttft_ms=stamps[0], last_token_ms=stamps[-1],
                   tpot_ms=(stamps[-1] - stamps[0]) / (tokens - 1),
                   token_gap_p95_ms=gaps[math.ceil(.95 * len(gaps)) - 1],
                   token_gap_p99_ms=gaps[math.ceil(.99 * len(gaps)) - 1])
    for key, value in timings.items():
        measured = metrics.get(key, value)
        if (not _finite(measured) or value <= 0
                or not math.isclose(value, measured, abs_tol=1e-6)):
            raise ValueError(f"invalid or inconsistent {key}")
    return {**metrics, **timings}


def _sample(result, item):
    inputs, outputs = result["prompt_ids"], result["token_ids"]
    if (not _ids(inputs) or len(inputs) != item["input_tokens"]
            or not _ids(outputs) or len(outputs) != item["max_tokens"]):
        raise ValueError("missing IDs or incorrect input/output token count")
    if isinstance(item["prompt"], list) and inputs != item["prompt"]:
        raise ValueError("engine changed input token IDs")
    if type(result.get("hits")) is not int or result["hits"] != 0:
        raise ValueError("require known zero prefix cache hits")
    return dict(input_digest=_digest(inputs), output_digest=_digest(outputs),
                length=len(inputs), max_tokens=len(outputs), hits=0,
                metrics=_timing(result["metrics"], len(outputs)), spec=result.get("spec"))


def _check_spec(spec, mtp, output_tokens):
    if not mtp:
        if spec is not None:
            raise ValueError("unexpected speculation on a non-MTP run")
        return
    if not isinstance(spec, dict):
        raise ValueError("missing per-request MTP1 evidence")
    steps, proposed, accepted = (spec.get(k) for k in
                                 ("num_spec_steps", "num_draft_tokens", "num_accepted_draft_tokens"))
    histogram = spec.get("acceptance_histogram")
    if (not _int(steps) or not _int(proposed) or not _int(accepted, 0)
            or not accepted <= proposed <= steps <= output_tokens
            or type(spec.get("num_spec_tokens", 1)) is not int or spec.get("num_spec_tokens", 1) != 1
            or (histogram is not None and _digest(histogram) != _digest([steps - accepted, accepted]))):
        raise ValueError("invalid MTP1 proposal or acceptance evidence")


def _aggregate(samples):
    metrics = [r["metrics"] for r in samples]
    return dict(ttft_ms=median(m["ttft_ms"] for m in metrics),
                tpot_ms=median(m["tpot_ms"] for m in metrics),
                last_token_ms=median(m["last_token_ms"] for m in metrics),
                p95_ms=max(m["token_gap_p95_ms"] for m in metrics),
                p99_ms=max(m["token_gap_p99_ms"] for m in metrics))


def _case(worker, item, suite, golden, mtp=False):
    name, n = item["case"], item["max_tokens"]
    request = dict(prompt=item["prompt"], max_tokens=n, ignore_eos=True)
    samples, expected = [], golden
    for i in range(-suite["warmup"], suite["reps"]):
        sample = _sample(worker.infer(request), item)
        _check_spec(sample["spec"], mtp, n)
        if expected is None:
            expected = sample
        else:
            for key in ("input_digest", "output_digest", "length", "max_tokens"):
                if sample[key] != expected[key]:
                    raise ValueError(f"{name} rep {i}: {key} differs from reference")
        if i >= 0:
            samples.append(sample)

    first = samples[0]
    return dict(case=name, batch_size=1, length=first["length"], timing_scope=SCOPE,
                input_tokens=first["length"], max_tokens=n,
                input_digest=first["input_digest"], output_digest=first["output_digest"],
                tokens=(n-1)*len(samples), checked_tokens=n*len(samples),
                prefix_hits=[r["hits"] for r in samples], prefix_hit_rate=0.0,
                **_aggregate(samples),
                stable=True, comparable=True, samples=samples,
                passed=golden is not None, accuracy=1 if golden is not None else None)


def _identity(cfg, suite):
    # Only the prefill budget and the draft graph flag are experimental controls.
    fixed = deepcopy(cfg)
    args = fixed["engine_args"]
    args.pop("max_num_batched_tokens")
    spec = args.get("speculative_config")
    if isinstance(spec, dict):
        spec.pop("enforce_eager", None)
    return dict(model=cfg["model_id"], device=cfg["device"], topology=cfg["topology"],
                dtype=args["dtype"], seed=args["seed"], timing_scope=SCOPE,
                warmup=suite["warmup"], reps=suite["reps"], synthetic=suite.get("synthetic", False),
                decode_tokens=[c["max_tokens"] - 1 for c in suite["cases"]],
                suite_digest=_digest(suite), engine_identity=_digest(fixed))


def _reference(reference, identity, cases, controls, cfg):
    if (reference.get("kind") != "observation" or reference.get("reference_ready") is not True
            or reference.get("passed") is not False or reference.get("accuracy") is not None
            or _digest({k: reference.get(k) for k in identity}) != _digest(identity)
            or not isinstance(reference.get("results"), list)
            or len(reference.get("results", [])) != len(cases)):
        raise ValueError("reference is not comparable or configuration changed")
    if (not all(k in reference for k in controls)
            or sum(reference[k] != v for k, v in controls.items()) > 1):
        raise ValueError("change at most one experimental control relative to the reference")
    baseline = deepcopy(cfg)
    args = baseline["engine_args"]
    args["max_num_batched_tokens"] = reference["max_num_batched_tokens"]
    mtp = args.get("speculative_config") is not None
    if mtp:
        args["speculative_config"]["enforce_eager"] = reference["draft_enforce_eager"]
    elif reference["draft_enforce_eager"] is not None:
        raise ValueError("unexpected draft flag on a non-MTP reference")
    _validate_config(baseline)
    prior = reference.get("runtime")
    if (not isinstance(prior, dict) or reference.get("config_digest") != _digest(baseline)
            or any(prior.get(k) != v for k, v in _execution(args).items())
            or prior.get("effective_budget") != args["max_num_batched_tokens"]
            or prior.get("max_num_batched_tokens") != args["max_num_batched_tokens"]
            or reference.get("evidence_digest") != _digest(
                {k: v for k, v in reference.items() if k != "evidence_digest"})):
        raise ValueError("invalid reference configuration or evidence digest")
    reps = identity["reps"]
    for row, item in zip(reference["results"], cases):
        n, m = item["input_tokens"], item["max_tokens"]
        if (row.get("comparable") is not True or row.get("stable") is not True
                or row.get("passed") is not False or row.get("accuracy") is not None
                or row.get("case") != item["case"] or row.get("batch_size") != 1
                or row.get("timing_scope") != SCOPE
                or row.get("input_tokens") != n or row.get("length") != n or row.get("max_tokens") != m
                or row.get("tokens") != (m - 1) * reps or row.get("checked_tokens") != m * reps
                or row.get("prefix_hit_rate") != 0 or not isinstance(row.get("prefix_hits"), list)
                or len(row["prefix_hits"]) != reps or not isinstance(row.get("samples"), list)
                or any(type(v) is not int or v != 0 for v in row["prefix_hits"])
                or len(row.get("samples", [])) != reps):
            raise ValueError("reference case matrix or cache evidence changed")
        for sample in row["samples"]:
            if (not isinstance(sample, dict) or not isinstance(sample.get("metrics"), dict)
                    or type(sample.get("hits")) is not int or sample["hits"] != 0
                    or any(sample.get(k) != row.get(k)
                           for k in ("input_digest", "output_digest", "length", "max_tokens"))):
                raise ValueError("reference sample mismatch")
            _check_spec(sample.get("spec"), mtp, m)
            if _digest(sample["metrics"]) != _digest(_timing(sample["metrics"], m)):
                raise ValueError("reference sample metrics disagree with packets")
        if any(not _finite(row.get(k)) or row[k] != v for k, v in _aggregate(row["samples"]).items()):
            raise ValueError("reference aggregates disagree with samples")
    return {row["case"]: row for row in reference["results"]}


def _runtime_identity(runtime):
    return {k: v for k, v in runtime.items() if k not in
            ("max_num_batched_tokens", "effective_budget", "draft_enforce_eager")}


def run(cfg, suite, reference=None):
    _validate_config(cfg)
    _validate_suite(suite)
    args = cfg["engine_args"]
    identity = _identity(cfg, suite)
    controls = dict(max_num_batched_tokens=args["max_num_batched_tokens"],
                    draft_enforce_eager=(args.get("speculative_config") or {}).get("enforce_eager"))
    golden = _reference(reference, identity, suite["cases"], controls, cfg) if reference is not None else {}

    from hybridinfer import create
    worker = create(dict(model="glm54", backend="vllm_ascend", engine_args=args))
    try:
        runtime = _runtime(worker, args)
        if reference is not None and (_digest(_runtime_identity(runtime)) !=
                                      _digest(_runtime_identity(reference["runtime"]))):
            raise ValueError("resolved engine configuration changed")
        results = [_case(worker, c, suite, golden.get(c["case"]), runtime["spec_method"] == "mtp")
                   for c in suite["cases"]]
    finally:
        worker.close()
    report = dict(**identity, **controls, config_digest=_digest(cfg), results=results, runtime=runtime,
                  kind="observation", reference_ready=True, passed=False, accuracy=None)
    if reference is not None:
        report.update(kind="verified", reference_ready=False, reference_digest=_digest(reference),
                      passed=True, accuracy=1)
        load_metrics(report)
    report["evidence_digest"] = _digest(report)
    return report


def _read(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def _write(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        f.write(data + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-cases", action="store_true", help="write fixed synthetic B1 inputs")
    mode.add_argument("--generate-configs", action="store_true", help="write the three prefill budgets")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args(argv)
    if a.output.exists():
        parser.error("choose a new output path")
    if a.generate_cases:
        if a.config or a.cases or a.reference:
            parser.error("--generate-cases accepts only --output and --seed")
        _write(a.output, synthetic_suite(54 if a.seed is None else a.seed))
        return
    if a.seed is not None or not a.config:
        parser.error("provide --config, --seed applies only to --generate-cases")
    if a.generate_configs:
        if a.cases or a.reference:
            parser.error("--generate-configs accepts only --config and --output")
        variants = prefill_configs(_read(a.config))
        a.output.mkdir(parents=True)
        for budget, cfg in variants.items():
            _write(a.output / f"{budget}.json", cfg)
        return
    if not a.cases:
        parser.error("provide --cases")
    report = run(_read(a.config), _read(a.cases), _read(a.reference) if a.reference else None)
    _write(a.output, report)
    for row in report["results"]:
        print(f"{row['case']}: TTFT={row['ttft_ms']:.3f} ms TPOT={row['tpot_ms']:.3f} ms "
              f"last={row['last_token_ms']:.3f} ms p95={row['p95_ms']:.3f} ms "
              f"hits={row['prefix_hits']}", flush=True)
    print(f"{report['kind']} reference_ready={report['reference_ready']} output={a.output}")


if __name__ == "__main__":
    main()
