"""Full GPQA Diamond with the model template's default Max reasoning and natural EOS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from . import glm54 as g
from . import glm54_answers as answers


OUTPUT = 131072


def prepare(cfg, inputs, checks):
    answers.validate(cfg, inputs, "A")
    cases = inputs["cases"]
    longest = max(c["input_tokens"] for c in cases)
    if (len(cases) != 198 or not all(c["task"] == "gpqa" and c["max_tokens"] == OUTPUT
                                     and c["case"] == f"gpqa-{i:04d}" for i, c in enumerate(cases, 1))
            or cfg["engine_args"]["max_model_len"] < longest + OUTPUT
            or any(checks.get(k) != 198 for k in ("matching_old_question_and_options", "unclosed_think_start"))
            or checks.get("reasoning_effort") != "template-default Max"
            or checks.get("ignore_eos") is not False or checks.get("max_prompt") != longest):
        raise ValueError("require 198 ordered Max Thinking prompts and full per-question output capacity")
    opts = answers.options(cfg, "A")
    # The short-answer 30-minute watchdog is inadequate for 131072 generated tokens.
    opts["timeout_s"] = 172800
    return opts


def observe(engine, out, state):
    step = engine.step

    def measured_step(*args, **kwargs):
        result = step(*args, **kwargs)
        if result:
            for row in result:
                for seq in row.outputs:
                    if seq.token_ids is not None:
                        state["delivered"] += len(seq.token_ids)
            count = state["delivered"]
            if count >= state["next_update"] or any(r.finished for r in result):
                state["next_update"] = count + 256
                status = dict(case=state["case"], tokens=count, elapsed_s=time.monotonic()-state["start"],
                              at_ns=time.time_ns())
                tmp = out / "progress.tmp"
                tmp.write_text(json.dumps(status))
                tmp.replace(out / "progress.json")
        return result

    engine.step = measured_step


def run(cfg, inputs, checks, out):
    from hybridinfer import create

    opts = prepare(cfg, inputs, checks)
    out.mkdir(parents=True, exist_ok=False)
    (out / "launch-0.json").write_text(json.dumps(dict(target="A", pid=os.getpid(), options=opts,
                                                       checks=checks, ignore_eos=False, max_tokens=OUTPUT)))
    print("MAX_THINKING", len(inputs["cases"]), "questions", "output", OUTPUT, "context",
          cfg["engine_args"]["max_model_len"], flush=True)
    worker = create(opts)
    try:
        runtime = g._runtime(worker, cfg["engine_args"])
        if runtime["max_model_len"] < checks["max_prompt"] + OUTPUT:
            raise RuntimeError("resolved context cannot accommodate the requested output")
        (out / "runtime.json").write_text(json.dumps(runtime))
        print("EFFECTIVE", runtime, flush=True)
        state = {}
        observe(worker.engine, out, state)
        with (out / "responses.jsonl").open("x") as stream:
            for i, c in enumerate(inputs["cases"], 1):
                state.update(case=c["case"], delivered=0, next_update=1, start=time.monotonic())
                print("BEGIN", i, c["case"], c["input_tokens"], OUTPUT, flush=True)
                answers.execute(worker, [c], stream)
                os.fsync(stream.fileno())
                print("END", i, c["case"], state["delivered"], flush=True)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "inputs", "checks", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    checks = json.loads(args.checks.read_text())
    raw = []
    for name, path in (("config.json", args.config), ("inputs.json", args.inputs)):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checks[name]:
            raise ValueError(f"changed {name}")
        raw.append(json.loads(data))
    run(*raw, checks, args.out)


if __name__ == "__main__":
    main()
