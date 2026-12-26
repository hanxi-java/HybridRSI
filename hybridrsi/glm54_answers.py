"""Greedy, natural-stop requests on the stock engine (A) and original TP8 Direct (B)."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace

from . import glm54 as g


def validate(cfg, suite, target):
    g._validate_config(cfg)
    args = cfg["engine_args"]
    if (target not in ("A", "B") or args["tensor_parallel_size"] != 8 or not args["enable_expert_parallel"]
            or args.get("speculative_config") is not None or not args.get("enforce_eager")
            or args["max_num_batched_tokens"] != 4096 or args["seed"] != 54):
        raise ValueError("requires the original TP8 EP8 eager baseline at 4096, no speculation")
    names = set()
    if not suite.get("cases"):
        raise ValueError("missing input cases")
    for c in suite["cases"]:
        if set(c) != {"case", "task", "prompt", "input_tokens", "max_tokens"}:
            raise ValueError("only stripped request fields are accepted, keep the answer key separate")
        if (not isinstance(c["case"], str) or not c["case"] or c["case"] in names
                or not g._ids(c["prompt"]) or len(c["prompt"]) != c["input_tokens"]
                or not g._int(c["max_tokens"])
                or c["input_tokens"] + c["max_tokens"] > args["max_model_len"]):
            raise ValueError("duplicate ID or invalid prompt/length")
        names.add(c["case"])


def options(cfg, target):
    opts = dict(model="glm54", engine_args=cfg["engine_args"].copy())
    if target == "A":
        return dict(opts, backend="vllm_ascend", timeout_s=1800)
    if target == "B":
        return dict(opts, backend="ascend950_direct", measure_deliveries=True,
                    moe_tp="off", kv_bytes=35 * 1024**3)
    raise ValueError("expected target A or B")


def execute(worker, cases, stream):
    """Only pass input IDs and stopping controls to the model, even on the primary."""
    for i, c in enumerate(cases):
        req = dict(prompt=c["prompt"], max_tokens=c["max_tokens"], ignore_eos=False)
        try:
            result = worker.infer(req if stream else None)
            if stream is None:
                continue
            if (result["prompt_ids"] != c["prompt"] or not g._ids(result["token_ids"])
                    or len(result["token_ids"]) > c["max_tokens"]
                    or result["finish_reason"] not in ("stop", "length")
                    or (result["finish_reason"] == "length" and len(result["token_ids"]) != c["max_tokens"])
                    or type(result["hits"]) is not int or result["hits"] != 0 or result["spec"] is not None):
                raise ValueError("unexpected input, length, finish reason, cache or speculation")
        except BaseException as exc:
            if stream is not None:
                print(json.dumps(dict(case=c["case"], result=dict(error=f"{type(exc).__name__}: {exc}"))),
                      file=stream, flush=True)
            raise
        print(json.dumps(dict(case=c["case"], result=result), allow_nan=False),
              file=stream, flush=True)
        print("SAMPLE", i + 1, c["case"], len(result["token_ids"]), result["finish_reason"],
              g._digest(result["token_ids"]), flush=True)


def run(cfg, inputs, target, out):
    from hybridinfer import create

    validate(cfg, inputs, target)
    opts = options(cfg, target)
    if target == "A" and int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("only one controller for A")
    out.mkdir(exist_ok=True, parents=True)
    local = int(os.environ.get("LOCAL_RANK", 0))
    with (out / f"launch-{local}.json").open("x") as f:
        json.dump(dict(target=target, pid=os.getpid(), options=opts, inputs_sha256=g._digest(inputs)), f)
    worker = create(opts)
    try:
        primary = target == "A" or worker.rank.primary
        view = worker if target == "A" else SimpleNamespace(engine=SimpleNamespace(vllm_config=worker.rank.cfg))
        runtime = g._runtime(view, cfg["engine_args"])
        if primary:
            with (out / "runtime.json").open("x") as f:
                json.dump(runtime, f)
            print("EFFECTIVE", runtime, flush=True)
        with ((out / "responses.jsonl").open("x") if primary else nullcontext()) as stream:
            execute(worker, inputs["cases"], stream)
        if target == "B":
            import torch
            rank = worker.rank
            with (out / f"rank-{local}.json").open("x") as f:
                json.dump(dict(chunk=rank.chunk, kv_bytes=rank.kv_bytes, capacity=rank.capacity,
                               device=torch.npu.current_device(), moe=worker.moe_tp.report(),
                               peak_bytes=torch.npu.max_memory_allocated(rank.device)), f)
    finally:
        worker.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=("A", "B"), required=True)
    for opt in ("config", "inputs", "out"):
        ap.add_argument("--" + opt, type=Path, required=True)
    args = ap.parse_args()
    run(json.loads(args.config.read_text()), json.loads(args.inputs.read_text()), args.target, args.out)


if __name__ == "__main__":
    main()
