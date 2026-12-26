"""CPU-side GPQA scoring from completed, flushed JSONL records. Never expose reasoning."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from . import glm54_accuracy as acc


def grade(item, raw, eos, tokenizer):
    if raw["case"] != item["case"] or item["task"] != "gpqa" or not item["meta"]["thinking_open"]:
        raise ValueError("unexpected question order or thinking prefix")
    result = raw["result"]
    row = acc._grade(item, result, set(eos), tokenizer)
    # Require exactly one reasoning delimiter and grade only the following answer.
    if row["status"] not in ("failed", "truncated"):
        ids = result["token_ids"][:row["first_eos"]]
        text = tokenizer.decode(ids, skip_special_tokens=False)
        valid = text.count("</think>") == 1 and "<think>" not in text
        row["thinking_closed"] = valid
        if not valid:
            row.pop("prediction", None)
            row.update(status="invalid_answer", reason="missing_or_ambiguous_thinking_boundary")
    return dict(case=item["case"], **row)


def summary(rows, n, exit_code):
    counts = acc._counts(rows)
    done = len(rows)
    return dict(questions=n, records=done, pending=n-done, exit_code=exit_code,
                complete=done == n and exit_code == 0 and not counts["failed"],
                correct=counts["correct"], wrong=counts["wrong"], truncated=counts["truncated"],
                failed=counts["failed"], invalid_answer=counts["invalid_answer"],
                natural_eos=counts["natural_eos"], stop_without_eos=counts["stop_without_eos"],
                terminated_accuracy=counts["accuracy"],
                full_accuracy=counts["correct"]/n if done == n and exit_code == 0 else None,
                output_tokens=sum(r.get("output_tokens", 0) for r in rows))


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def follow(job, key, out, tokenizer, eos):
    checks = json.loads((job / "checks.json").read_text())
    data = key.read_bytes()
    if sha256(data).hexdigest() != checks["answers.json"]:
        raise ValueError("wrong grading key")
    items = json.loads(data)["cases"]
    if len(items) != 198 or not all(c["max_tokens"] == 131072 for c in items):
        raise ValueError("not the Max Thinking suite")
    out.mkdir(parents=True, exist_ok=True)
    source, status = job / "answers/responses.jsonl", job / "exit"
    position, rows = 0, []
    while True:
        code = status.read_text().strip() if status.exists() else ""
        before = len(rows)
        if source.exists():
            with source.open("rb") as stream:
                stream.seek(position)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    row = grade(items[len(rows)], json.loads(line), eos, tokenizer)
                    row["record_sha256"] = sha256(line).hexdigest()
                    rows.append(row)
                    position = stream.tell()
        if not before or len(rows) != before or code:
            stats = summary(rows, len(items), int(code) if code else None)
            if before or rows or code or not (out / "summary.json").exists():
                atomic(out / "items.json", rows)
                atomic(out / "summary.json", stats)
                print("SCORED", stats, flush=True)
        if code:
            return
        time.sleep(15)


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("job", "key", "out", "model"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = json.loads((args.model / "generation_config.json").read_text())["eos_token_id"]
    follow(args.job, args.key, args.out, tok, eos)


if __name__ == "__main__":
    main()
