"""One fresh process per arm or judge. Only the trusted controller supplies jobs."""
import json
from copy import deepcopy
import os
from pathlib import Path
import socket
import sys
import time


def _open(job):
    from hybridrsi import glm54 as g

    scene, knobs = job["scenario"], job["knobs"]
    if scene["model"] == "local":
        from hybridinfer.fitness import LocalWorker
        opts = dict(scene.get("options", {}), device=scene["device"])
        opts.update({k: v for k, v in knobs.items() if k == "prefill_chunk"})
        worker = LocalWorker(opts, packed_decode=knobs.get("packed_decode", False))
        return worker, worker.identity()
    from hybridinfer import create
    cfg = deepcopy(scene["config"])
    args = cfg["engine_args"]
    if "max_num_batched_tokens" in knobs:
        args["max_num_batched_tokens"] = knobs["max_num_batched_tokens"]
    if job["judge"]:
        args.pop("speculative_config", None)
        args.pop("per_request_spec_decode_metrics", None)
        args["logprobs_mode"] = "raw_logprobs"
    elif "draft_enforce_eager" in knobs:
        args["speculative_config"]["enforce_eager"] = knobs["draft_enforce_eager"]
    g._validate_config(cfg)
    worker = create(dict(model="glm54", backend="vllm_ascend", engine_args=args))
    try:
        runtime = g._runtime(worker, args)
        return worker, runtime
    except BaseException:
        worker.close()
        raise


def _timed(worker, prompt, n):
    """Measure the entire synchronous call. Never use engine-reported throughput."""
    from hybridrsi import glm54 as g

    request = dict(prompt=list(prompt), max_tokens=n, ignore_eos=True)
    start = time.perf_counter_ns()
    result = worker.infer(request)
    wall = (time.perf_counter_ns() - start) / 1e6
    if (result["prompt_ids"] != prompt or not g._ids(result["token_ids"])
            or len(result["token_ids"]) != n or type(result["hits"]) is not int
            or result["hits"] != 0 or wall <= 0):
        raise ValueError("invalid fixed-length request or cache hit")
    return result, wall


def run(job):
    from hybridrsi import glm54 as g
    import torch

    worker, runtime = _open(job)
    try:
        results = []
        for item in job["requests"]:
            prompt = item["prompt"]
            if job["judge"]:
                results.append(worker.score(prompt, item["output"]))
                continue
            n = item["max_tokens"]
            for rep in range(-job["warmup"], job["reps"]):
                # Bracketing prevents a one-off prefill cost from being charged
                # against decode. These one-token probes never enter the gate.
                _, before = _timed(worker, prompt, 1)
                result, wall = _timed(worker, prompt, n)
                _, after = _timed(worker, prompt, 1)
                sample = g._sample(result, dict(item, input_tokens=len(prompt)))
                g._check_spec(sample["spec"], bool(runtime.get("spec_method")), n)
                if sample["metrics"]["last_token_ms"] > wall:
                    raise ValueError("delivery trace exceeds request wall clock")
                if rep >= 0:
                    results.append(dict(output=result["token_ids"], input_digest=sample["input_digest"],
                                        packets=sample["metrics"]["packets"], wall_ms=wall,
                                        prefill_ms=[before, after], spec=sample["spec"]))
        return dict(job=g._digest(job), runtime=runtime, results=results,
                    host=socket.gethostname(), torch=str(torch.__version__),
                    visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    finally:
        worker.close()


if __name__ == "__main__":
    # -I omits user packages and PYTHONPATH. Restore only the toolkit paths
    # needed by Ascend workers (notably acl.so), never a candidate's PYTHONPATH.
    toolkit = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if toolkit and Path(toolkit).is_absolute():
        for sub in ("python/site-packages", "opp/built-in/op_impl/ai_core/tbe"):
            path = Path(toolkit) / sub
            if path.is_dir():
                sys.path.append(str(path))
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path.cwd())]
    source, target = map(Path, sys.argv[1:])
    if not Path("hybridinfer/__init__.py").is_file():
        raise ValueError("expected a HybridInfer checkout")
    report = run(json.loads(source.read_text(encoding="utf8")))
    target.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
