"""Run HybridInfer's colocated GLM-5.4 Direct route under torchrun, one group at a time."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time

from . import glm54 as g
from . import glm54_direct as audit


def plan(cfg, suite, allocation, mode, comm, kv_gib):
    audit._validate(cfg, suite)
    args = cfg["engine_args"]
    budget = args["max_num_batched_tokens"]
    if type(allocation) is not int or not budget <= allocation <= args["max_model_len"]:
        raise ValueError("request budget must fit in the static allocation")
    if mode == "record" and comm not in ("off", "broadcast"):
        raise ValueError("verification and probing cannot be used for timing")
    if mode == "screen" and (budget != 4096 or allocation < 8192 or comm != "off"):
        raise ValueError("screen requires 4096 baseline, >=8192 allocation and unmodified collectives")
    if type(kv_gib) is not int or kv_gib < 1:
        raise ValueError("positive per-rank KV GiB limit required")
    return dict(model="glm54", backend="ascend950_direct",
                engine_args=dict(args, max_num_batched_tokens=allocation),
                kv_bytes=kv_gib * 1024**3, measure_deliveries=True, moe_tp=comm)


def jobs(suite, mode, budget):
    if mode == "record":
        yield from audit.requests(suite, prefill_chunk=budget)
        return
    rows = suite["cases"]
    yield "short", -1, dict(prompt=rows[0]["prompt"][:128], max_tokens=8,
                            ignore_eos=True, prefill_chunk=budget)
    if mode == "smoke":
        for n in [1, 2, 7, 8, 9, budget - 1, budget, budget + 1, 2 * budget + 1]:
            yield f"tail-{n}", 0, dict(prompt=rows[-1]["prompt"][:n], max_tokens=4,
                                       ignore_eos=True, prefill_chunk=budget)
        return
    for item in rows[-1:] if mode == "capacity" else rows:
        for chunk in ([4096, 8192] if mode == "screen" else [budget]):
            yield item["case"], 0, dict(prompt=item["prompt"], max_tokens=item["max_tokens"],
                                        ignore_eos=True, prefill_chunk=chunk)


def resolved(rank, physical, budget):
    # Check the real vLLM allocation before reporting the Direct request budget.
    effective = g._runtime(SimpleNamespace(engine=SimpleNamespace(vllm_config=rank.cfg)), physical)
    if rank.chunk != effective["effective_budget"] or rank.chunk < budget:
        raise ValueError("inconsistent physical token capacity")
    return dict(effective, allocation_chunk=rank.chunk, max_num_batched_tokens=budget,
                effective_budget=budget, kv_bytes=rank.kv_bytes, pages=rank.pages.layout.count)


def gather(tp, value):
    import torch.distributed as dist
    rows = [None] * tp.world_size
    dist.all_gather_object(rows, value, group=tp.cpu_group)
    return rows


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def run(opts, cfg, suite):
    from hybridinfer import create
    import torch

    budget = cfg["engine_args"]["max_num_batched_tokens"]
    launch = plan(cfg, suite, opts.allocation, opts.mode, opts.moe_tp, opts.kv_gib)
    if opts.mode != "record" and (opts.reference or opts.manifest):
        raise ValueError("only record accepts a manifest or reference")
    out = opts.out
    out.mkdir(parents=True, exist_ok=True)
    local = int(os.environ["LOCAL_RANK"])
    save(out / f"launch-{local}.json", dict(options=launch, mode=opts.mode, pid=os.getpid()))
    worker = create(launch)
    rank = worker.rank
    try:
        live = resolved(rank, launch["engine_args"], budget)
        rows = gather(rank.tp, (torch.npu.current_device(), live))
        devices = [r[0] for r in rows]
        if devices != list(range(8)) or any(r[1] != live for r in rows):
            raise RuntimeError("inconsistent TP8 launch")
        recording = nullcontext()
        if rank.primary:
            print("EFFECTIVE", live, flush=True)
            save(out / "runtime.json", live)
            if opts.mode == "record":
                provenance = None
                if opts.manifest:
                    provenance = json.loads(opts.manifest.read_text())
                    provenance.update(device_ids=devices, rank_chunks=[r[1]["effective_budget"] for r in rows])
                recording = audit.Recorder(out / "trace.jsonl", cfg, suite, runtime=live,
                                           provenance=provenance, reference=opts.reference,
                                           switches=dict(moe_broadcast=opts.moe_tp == "broadcast"))
        with recording as rec:
            baseline = None
            for index, (case, rep, req) in enumerate(jobs(suite, opts.mode, budget)):
                if rank.primary:
                    print("BEGIN", time.time(), case, rep, req["prefill_chunk"], flush=True)
                result = worker.infer(req if rank.primary else None)
                if rank.primary:
                    if rec is not None:
                        rec.add(case, rep, result)
                    else:
                        save(out / f"result-{index:02d}.json", dict(case=case, rep=rep, result=result))
                    n, m = len(req["prompt"]), req["max_tokens"]
                    sample = g._sample(result, dict(prompt=req["prompt"], input_tokens=n, max_tokens=m))
                    met = sample["metrics"]
                    if (met["prefill_chunk"] != req["prefill_chunk"] or met["cache_end"] != n + m - 1
                            or met["prefill_steps"] != (n - 1) // req["prefill_chunk"] + 1):
                        raise RuntimeError("unexpected Direct schedule")
                    print("END", time.time(), case, rep, met["prefill_chunk"], sample["output_digest"],
                          {k: met[k] for k in ("ttft_ms", "tpot_ms", "last_token_ms", "token_gap_p95_ms")},
                          flush=True)
                    if opts.mode == "screen" and rep == 0:
                        if req["prefill_chunk"] == 4096:
                            baseline = result["token_ids"]
                        else:
                            audit._compare("token_ids", result["token_ids"], baseline)
            reports = gather(rank.tp, dict(moe=worker.moe_tp.report(),
                                           peak_bytes=torch.npu.max_memory_allocated(rank.device),
                                           free_bytes=torch.npu.mem_get_info(rank.device)[0]))
            if rank.primary:
                save(out / "ranks.json", reports)
                print("RANKS", reports, flush=True)
            moe = [r["moe"] for r in reports]
            if opts.moe_tp != "off" and (any(r["rejection"] or not r["hits"] for r in moe)
                                         or len({r["hits"] for r in moe}) != 1
                                         or (opts.moe_tp == "verify" and any(r["hits"] != r["verified"] for r in moe))):
                raise RuntimeError("single-row MoE path not established on all ranks")
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "cases", "out", "reference", "manifest"):
        parser.add_argument("--" + name, type=Path, required=name not in ("reference", "manifest"))
    parser.add_argument("--mode", choices=("smoke", "capacity", "diagnostic", "screen", "record"), required=True)
    parser.add_argument("--moe-tp", choices=("off", "probe", "verify", "broadcast"), default="off")
    parser.add_argument("--allocation", type=int, required=True)
    parser.add_argument("--kv-gib", type=int, default=35)
    opts = parser.parse_args()
    run(opts, json.loads(opts.config.read_text()), json.loads(opts.cases.read_text()))


if __name__ == "__main__":
    main()
