"""Trusted, cold-process EvoInfer protocol for hybridrsi optimize."""
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
from statistics import median
import subprocess
import time
from uuid import uuid4

from . import glm54 as g
from .experiment import _digest, _incumbent, _run, _source, _write
from .fitness import Gate, METRICS, SPLITS, calibrate, decide, gains


def _workload(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(rows, list) or not rows or any(
            not isinstance(r, dict) or not g._ids(r.get("prompt"))
            or not g._int(r.get("max_tokens"), 2) for r in rows)):
        raise ValueError("each split needs nonempty prompts and max_tokens >= 2")
    return [dict(prompt=r["prompt"], max_tokens=r["max_tokens"]) for r in rows]


def _version(task, base):
    cwd = (base / task["cwd"]).resolve(strict=True)
    if not (cwd / "hybridinfer/fitness.py").is_file():
        raise ValueError("expected HybridInfer with the fitness adapter")
    return _source(task, base)


def _validate(plan, base):
    scene, policy = plan["scenario"], plan["fitness"]
    if (policy["strategy"] != "evoinfer" or scene["model"] not in ("glm54", "local")
            or not g._known(scene["device"])):
        raise ValueError("expected evoinfer and an explicit model and device")
    if set(policy) - {"strategy", "reference", "dev", "holdout", "gate", "primary",
                      "warmup", "reps", "extra_pairs"}:
        raise ValueError("unknown fitness option")
    if set(plan) - {"scenario", "fitness", "baseline", "candidates", "gates",
                    "aa_pairs", "pairs", "timeout_s"}:
        raise ValueError("unsupported EvoInfer plan field")
    Gate(**policy.get("gate", {}))
    primary = policy.get("primary", list(METRICS))
    if not isinstance(primary, list) or not primary or not set(primary) <= set(METRICS):
        raise ValueError("invalid primary metrics")
    gates = plan.get("gates", {})
    if (set(gates) - {"min_gain", "max_p95_growth", "max_tpot_ms", "max_p95_ms"}
            or not all(g._finite(x) for x in gates.values()) or gates.get("min_gain", .03) >= 1):
        raise ValueError("invalid EvoInfer gates")
    if not (g._int(plan.get("aa_pairs", 14), 3) and g._int(plan.get("pairs", 3), 3)
            and g._int(policy.get("extra_pairs", 2), 0) and g._int(policy.get("warmup", 1))
            and g._int(policy.get("reps", 3))):
        raise ValueError("need >=3 A/A and A/B pairs, positive warmup/reps and nonnegative extra_pairs")
    if scene["model"] == "glm54":
        cfg = scene["config"]
        g._validate_config(cfg)
        if scene["device"] != cfg["device"]:
            raise ValueError("GLM device mismatch")
        allowed = {"max_num_batched_tokens", "draft_enforce_eager"}
    else:
        allowed = {"prefill_chunk", "packed_decode"}
        if scene.get("options", {}).get("checkpoint"):
            raise ValueError("use the deterministic local decoder or a fixed GLM checkpoint")
    tasks = [plan["baseline"], *plan["candidates"]]
    if not plan["candidates"] or len({t["name"] for t in tasks}) != len(tasks):
        raise ValueError("expected uniquely named baseline and candidates")
    for task in [policy["reference"], *tasks]:
        if (set(task) - {"name", "cwd", "knobs", "hypothesis"}
                or not g._known(task["name"]) or set(task.get("knobs", {})) - allowed):
            raise ValueError("only checkout and supported tuning knobs can vary")
        for key, value in task.get("knobs", {}).items():
            if key in ("packed_decode", "draft_enforce_eager"):
                if type(value) is not bool:
                    raise ValueError("expected a boolean tuning option")
            elif not g._int(value):
                raise ValueError("expected a positive tuning budget")
            if key == "draft_enforce_eager" and (task is policy["reference"] or
                    not scene["config"]["engine_args"].get("speculative_config")):
                raise ValueError("draft knob requires a speculative timed engine")
        _version(task, base)
    splits = {s: _workload(base / policy[s]) for s in SPLITS}
    prompts = [tuple(r["prompt"]) for rows in splits.values() for r in rows]
    if len(prompts) != len(set(prompts)):
        raise ValueError("duplicate prompt or dev/holdout overlap")
    if scene["model"] == "glm54" and any(
            len(r["prompt"]) + r["max_tokens"] + 2 > cfg["engine_args"]["max_model_len"]
            for rows in splits.values() for r in rows):
        raise ValueError("reserve context for the random prefix and judge token")
    return splits


def _throughput(rows):
    return dict(decode=1000 * sum(n - 1 for n, _ in rows) /
                math.fsum(t["decode_ms"] for _, t in rows),
                e2e=1000 * sum(n for n, _ in rows) /
                math.fsum(t["elapsed_ms"] for _, t in rows))


class Trial:
    def __init__(self, plan, base, folder, splits):
        self.scene, self.policy = plan["scenario"], plan["fitness"]
        self.base, self.folder, self.splits = base, folder, splits
        self.timeout = plan.get("timeout_s", 1800)
        self.traces = set()
        self.identity = None
        self.outputs = {}
        self.timings = defaultdict(list)

    def invoke(self, task, name, rows, judge=False):
        job = dict(scenario=self.scene, knobs=task.get("knobs", {}), requests=rows,
                   judge=judge, nonce=uuid4().hex, warmup=self.policy.get("warmup", 1),
                   reps=self.policy.get("reps", 3))
        source = self.folder / (name + "-input.json")
        _write(source, job)
        cmd = ["{python}", "-I", str(Path(__file__).with_name("fitness_worker.py")),
               str(source), "{output}"]
        env = {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"} if self.scene["device"] == "cpu" else {}
        start = time.monotonic()
        result = _run(dict(name=name, cwd=task["cwd"], cmd=cmd, env=env),
                      self.base, self.folder / (name + ".json"), self.timeout)
        wall = (time.monotonic() - start) * 1000
        if result["job"] != g._digest(job) or len(result["results"]) != len(rows) * (1 if judge else job["reps"]):
            raise ValueError("wrong job or incomplete measurements")
        runtime = result["runtime"]
        if self.scene["model"] == "glm54":
            runtime = g._runtime_identity(runtime)
            # The reference deliberately has no speculative draft.
            for k in ("spec_method", "num_speculative_tokens", "draft_load_format"):
                runtime.pop(k, None)
        identity = _digest([runtime, result["host"], result["visible"], result["torch"]])
        if self.identity is not None and self.identity != identity:
            raise ValueError("device, runtime or model changed")
        self.identity = identity
        if not judge and sum(r["wall_ms"] + sum(r["prefill_ms"]) for r in result["results"]) > wall:
            raise ValueError("reported timing exceeds process wall clock")
        return result["results"]

    def arm(self, task, name, rows, labels, role):
        samples = self.invoke(task, name, rows)
        by_split, trace = defaultdict(list), []
        for i, sample in enumerate(samples):
            index = i // self.policy.get("reps", 3)
            item, split = rows[index], labels[index]
            n, output = item["max_tokens"], sample["output"]
            if (not g._ids(output) or len(output) != n
                    or sample["input_digest"] != g._digest(item["prompt"])):
                raise ValueError("changed workload or incomplete token trajectory")
            timing = g._timing(dict(packets=sample["packets"], elapsed_ms=sample["wall_ms"]), n)
            bracket = sample["prefill_ms"]
            if (len(bracket) != 2 or not all(g._finite(x) and x > 0 for x in bracket)
                    or min(bracket) >= sample["wall_ms"]):
                raise ValueError("invalid bracketing prefill or nonpositive decode duration")
            timing["decode_ms"] = sample["wall_ms"] - min(bracket)
            trace.append([float(t) for t, count in sample["packets"] for _ in range(count)])
            by_split[split].append((n, timing))
            if role:
                self.timings[role, index].append(timing)
                trajectory = dict(prompt=item["prompt"], output=output)
                key = _digest(trajectory)
                self.outputs.setdefault(key, (trajectory, Counter()))[1][role] += 1
        fingerprint = _digest(trace)
        if fingerprint in self.traces:
            raise ValueError("reused delivery trace")
        self.traces.add(fingerprint)
        return {f"{s}.{k}": v for s in SPLITS for k, v in _throughput(by_split[s]).items()}

    def pair(self, parent, challenger, name, null=False):
        # Match both arms exactly. Fresh nonce per request, with explicit zero cache hits.
        vocab = self.scene.get("options", {}).get("vocab_size", 256)
        rows, labels = [], []
        for split in SPLITS:
            for item in self.splits[split]:
                rows.append(dict(item, prompt=[secrets.randbelow(vocab), *item["prompt"]]))
                labels.append(split)
        a = self.arm(parent, name + "-a", rows, labels, None if null else "parent")
        b = self.arm(challenger, name + "-b", rows, labels, None if null else "candidate")
        return dict(parent=a, trial=b, gain=gains(a, b))

    def judge(self, name):
        rows = [row for row, _ in self.outputs.values()]
        scores = self.invoke(self.policy["reference"], name, rows, judge=True)
        gate = Gate(**self.policy.get("gate", {}))
        gaps = defaultdict(list)
        for (row, roles), values in zip(self.outputs.values(), scores):
            if not isinstance(values, list) or len(values) != len(row["output"]):
                raise ValueError("missing reference positions")
            for role, count in roles.items():
                gaps[role].extend(values * count)
        return {role: gate.check(gaps[role]) for role in ("parent", "candidate")}

    def slo(self, gates):
        failures = []
        for i in range(sum(map(len, self.splits.values()))):
            a, b = (self.timings[role, i] for role in ("parent", "candidate"))
            tails = [x["token_gap_p95_ms"] for x in b]
            if (max(tails) > gates.get("max_p95_ms", math.inf)
                    or max(x["tpot_ms"] for x in b) > gates.get("max_tpot_ms", math.inf)
                    or median(tails) > median(x["token_gap_p95_ms"] for x in a)
                    * (1 + gates.get("max_p95_growth", .05))):
                failures.append(i)
        return failures


def _measure(trial, parent, candidate, plan, receipt):
    gates = plan.get("gates", {})
    aa = [trial.pair(parent, parent, f"aa-{i}", null=True) for i in range(plan.get("aa_pairs", 14))]
    receipt["null_pairs"] = aa
    noise = calibrate([p["gain"] for p in aa], gates.get("min_gain", .03))
    receipt["noise"] = noise
    pairs = receipt["measurements"] = []
    count = plan.get("pairs", 3)
    for i in range(count + trial.policy.get("extra_pairs", 2)):
        pairs.append(trial.pair(parent, candidate, f"ab-{i}"))
        if i + 1 < count:
            continue
        quality = receipt["correctness"] = trial.judge(f"judge-{i}")
        if not all(q["passed"] for q in quality.values()):
            receipt["verdict"] = "rejected_correctness"
            return
        decision = decide([p["gain"] for p in pairs], noise, trial.policy.get("primary", METRICS))
        receipt.update(decision)
        if not decision["uncertain"]:
            break
    receipt["slo_failures"] = trial.slo(gates)
    if receipt["slo_failures"] and receipt["verdict"] == "accepted":
        receipt["verdict"] = "rejected_slo"


def evolve(path, plan, root, resume):
    """Advance the incumbent immediately, without modifying the frozen judge."""
    base, scene = path.parent, plan["scenario"]
    splits = _validate(plan, base)
    ref = plan["fitness"]["reference"]
    frozen = _version(ref, base)
    protocol = _digest(["evoinfer-bracket-v1", plan["fitness"], splits, frozen, plan.get("aa_pairs", 14),
                        plan.get("pairs", 3), socket.gethostname(), os.environ.get("ASCEND_RT_VISIBLE_DEVICES")])
    if not g._finite(plan.get("timeout_s", 1800)) or plan.get("timeout_s", 1800) <= 0:
        raise ValueError("expected positive timeout_s")
    scenario = root / _digest(scene)[:20]
    parent, previous = _incumbent(path, plan, scenario, resume)
    if resume and (scenario / "latest.json").is_file() and not previous:
        raise ValueError("incumbent or gates changed; start a fresh run")
    folder = scenario / (time.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    folder.mkdir(parents=True, mode=0o700)
    shutil.copyfile(path, folder / "plan.json")
    seen = set()
    if previous:
        last = json.loads((scenario / "latest.json").read_text(encoding="utf8"))
        if last.get("fitness_protocol") != protocol:
            raise ValueError("reference, inputs or fitness protocol changed; start a fresh run")
        seen.update(last["seen"])
    start = time.monotonic()
    baseline, decisions = parent["name"], []
    current = _version(parent, base)
    for i, task in enumerate(plan["candidates"]):
        source = _version(task, base)
        key = _digest([task, source])
        if task is parent or key in seen:
            continue
        receipt = dict(name=task["name"], parent=parent["name"], index=i, folder=folder.name,
                       hypothesis=task.get("hypothesis"), source_digests=[current, source],
                       accepted=False)
        subdir = folder / str(i)
        subdir.mkdir()
        try:
            if (current, parent.get("knobs", {})) == (source, task.get("knobs", {})):
                receipt["verdict"] = "no_change"
            else:
                _measure(Trial(plan, base, subdir, splits), parent, task, plan, receipt)
            if source != _version(task, base):
                raise ValueError("candidate changed during measurement")
            seen.add(key)
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError,
                subprocess.SubprocessError) as exc:
            receipt.update(reason=f"{type(exc).__name__}: {exc}", verdict="error")
        if frozen != _version(ref, base) or current != _version(parent, base):
            raise ValueError("reference or parent changed; refusing promotion")
        if receipt["verdict"] == "accepted":
            parent, current = task, source
            receipt["accepted"] = True
        decisions.append(receipt)
        _write(folder / f"decision-{i}.json", receipt)
    result = dict(scenario=scene, folder=folder.name, baseline=baseline, resumed_from=previous,
                  recommendation=parent["name"], task_digest=_digest(parent), source_digest=current,
                  reference_digest=frozen, fitness_protocol=protocol, gates=plan.get("gates", {}),
                  seen=sorted(seen), elapsed_s=time.monotonic()-start, decisions=decisions,
                  status="evaluated" if decisions else "no_new_candidate")
    _write(folder / "result.json", result)
    _write(scenario / "latest.json", result)
    return dict(evidence=str(folder), **result)
