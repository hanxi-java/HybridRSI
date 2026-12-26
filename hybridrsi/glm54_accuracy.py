"""Offline task accuracy before token parity. Keep answer-bearing suites on the evaluator."""

import csv
from hashlib import sha256
import json
from math import comb, factorial
from pathlib import Path
from random import Random
import re

from . import glm54 as g


LENGTHS = tuple(n for n, _ in g.MATRIX)
LETTERS = "ABCD"


def _rows(path):
    ext = path.suffix.lower()
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError:
            try:
                import pandas as pd
                return pd.read_parquet(path).to_dict("records")
            except ImportError as exc:
                raise ValueError("Parquet needs locally installed pyarrow or pandas with a parquet engine") from exc
        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8-sig", newline="") as f:
        if ext == ".csv":
            return list(csv.DictReader(f))
        if ext == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        if ext == ".json":
            data = json.load(f)
            if isinstance(data, dict):
                known = [data[k] for k in ("data", "rows", "diamond", "train", "test") if k in data]
                if len(known) > 1:
                    raise ValueError("select one GPQA split")
                return known[0] if known else [data]
            return data
    raise ValueError("expected a local GPQA CSV, JSON, JSONL or Parquet file")


def _gpqa_row(raw):
    row = {re.sub("[^a-z0-9]", "", key.lower()): val for key, val in raw.items() if isinstance(key, str)}
    question = row["question"]
    if "incorrectanswer1" in row:
        options = [row["correctanswer"]] + [row[f"incorrectanswer{i}"] for i in range(1, 4)]
        correct = 0
    else:
        options = row.get("choices", row.get("options"))
        if options is None:
            options = [row[k.lower()] for k in LETTERS]
        if isinstance(options, dict):
            if "text" in options:
                if list(options.get("label", LETTERS)) != list(LETTERS):
                    raise ValueError("unexpected choice labels")
                options = options["text"]
            else:
                options = [options[k] for k in LETTERS]
        if hasattr(options, "tolist"):
            options = options.tolist()
        correct = row.get("answer", row.get("correctanswer", row.get("answerkey")))
        if isinstance(correct, str):
            key = correct.strip().upper()
            correct = LETTERS.index(key) if len(key) == 1 and key in LETTERS else options.index(correct)
    if (not isinstance(question, str) or not question.strip() or not isinstance(options, list)
            or len(options) != 4 or not all(isinstance(x, str) and x.strip() for x in options)
            or len({x.strip() for x in options}) != 4 or type(correct) is not int or not 0 <= correct < 4):
        raise ValueError("expected a question, four distinct options and a known answer")
    return question.strip(), [x.strip() for x in options], correct


def _gpqa(path, limit, seed):
    path = Path(path)
    if not path.is_file():
        raise ValueError("provide a local GPQA file")
    rows = _rows(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or invalid GPQA input")
    if limit is not None and (not g._int(limit) or limit > len(rows)):
        raise ValueError("invalid GPQA limit")
    indices = list(range(len(rows)))
    if limit is not None and limit < len(rows):
        Random(f"subset/{seed}").shuffle(indices)
        indices = indices[:limit]
    for i in indices:
        try:
            question, choices, correct = _gpqa_row(rows[i])
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid GPQA row {i+1}: {exc}") from exc
        perm = list(range(4))
        Random(f"choices/{seed}/{i}").shuffle(perm)
        options = "\n".join(f"{label}. {choices[j]}" for label, j in zip(LETTERS, perm))
        content = (f"{question}\n\n{options}\n\n"
                   "Reply with exactly one letter (A, B, C or D). Do not include any explanation.")
        yield f"gpqa-{i+1:04d}", content, LETTERS[perm.index(correct)], dict(source_row=i+1)


def math_answer(meta):
    """Compute the integer target independently of the generator's closed forms."""
    a, b, c = meta["operands"]
    kind = meta["kind"]
    if kind == "product":
        return sum([a]*b)-c
    if kind == "sequence":
        return sum(a+i*b for i in range(c))
    if kind == "linear":
        q, rem = divmod(c-b, a)
        if rem:
            raise ValueError("nonintegral root")
        return q
    if kind == "choose":
        return factorial(a)//(factorial(b)*factorial(a-b))
    if kind == "difference":
        return (a-b)*(a+b)
    if kind == "division":
        return a-(a//b)*b
    raise ValueError("unknown arithmetic task")


def _math(count, seed):
    rng = Random(f"math/{seed}")
    used = set()
    while len(used) < count:
        i = len(used)
        kind = ("product", "sequence", "linear", "choose", "difference", "division")[i % 6]
        a, b, c = rng.randint(100, 999), rng.randint(11, 89), rng.randint(21, 97)
        if kind == "product":
            question, answer = f"计算 {a} × {b} − {c}。", a*b-c
        elif kind == "sequence":
            question = f"等差数列首项为 {a}，公差为 {b}，求前 {c} 项的和。"
            answer = c*(2*a+(c-1)*b)//2
        elif kind == "linear":
            answer, c = c, a*c+b
            question = f"若 {a}x + {b} = {c}，求整数 x。"
        elif kind == "choose":
            a, b, c = rng.randint(15, 50)+i//6, rng.randint(3, 7), 0
            question, answer = f"从 {a} 本不同的书中选 {b} 本，不计顺序，共有多少种选法？", comb(a, b)
        elif kind == "difference":
            c = 0
            question, answer = f"计算 {a} 的平方减去 {b} 的平方。", a*a-b*b
        else:
            a, c = a*100+c, 0
            question, answer = f"{a} 除以 {b} 的非负余数是多少？", a % b
        if question in used:
            continue
        used.add(question)
        meta = dict(kind=kind, operands=[a, b, c])
        if math_answer(meta) != answer:
            raise ValueError("arithmetic verification failed")
        yield f"math-{i+1:03d}", question+"只输出十进制整数，不要解释。", str(answer), meta


def _encode(tokenizer, text):
    try:
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    except TypeError as exc:
        if "verbose" not in str(exc):
            raise
        ids = tokenizer.encode(text, add_special_tokens=False)
    if not g._ids(ids):
        raise ValueError("expected nonempty token ID list")
    return ids


def _render(tokenizer, content, thinking):
    rendered, effort = content, None
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": content}]
        options = dict(tokenize=False, add_generation_prompt=True)
        if not thinking:
            options["reasoning_effort"] = effort = "low"
        try:
            rendered = tokenizer.apply_chat_template(messages, **options)
        except TypeError as exc:
            if not effort or "reasoning_effort" not in str(exc):
                raise
            del options["reasoning_effort"]
            effort = None
            rendered = tokenizer.apply_chat_template(messages, **options)
        if rendered.count(content) != 1:
            raise ValueError("chat template dropped or duplicated the user content")
    tail = rendered.split(content, 1)[1]
    opened = tail.rfind("<think>") > tail.rfind("</think>")
    closed = opened and not thinking
    if closed:
        rendered += "</think>\n"
    return rendered, dict(requested_effort=effort, appended_think_close=closed, thinking_open=opened and thinking)


def _fit(tokenizer, start, end, records, target, rng):
    """Vary whole distractor lines and a short alphanumeric checksum inside the user turn."""
    checksum = "".join(rng.choice("ABCDEFGHJKMNPQRSTVWX")+str(rng.randrange(10)) for _ in range(96))
    label = "目录校验串 "
    def segment(n, width):
        return start + "".join(records[:n]) + label + checksum[:width] + "\n" + end

    overhead = len(_encode(tokenizer, segment(0, 16))) - 16
    rate = len(_encode(tokenizer, "".join(records[:16]))) / 16
    n = max(0, int((target-overhead-32)/rate))
    width, tried = 32, set()
    for _ in range(20):
        if n > len(records) or (n, width) in tried:
            break
        tried.add((n, width))
        text = segment(n, width)
        delta = target-len(_encode(tokenizer, text))
        if not delta:
            return text
        if 1 <= width+delta <= len(checksum) and (n, width+delta) not in tried:
            width += delta
        else:
            n, width = max(0, n+int((delta+width-32)//rate)), 32
            if (n, width) in tried:
                n = max(0, n-1)
    raise ValueError(f"cannot fit {target} tokens without changing the template or needle")


def retrieval_case(tokenizer, length, depth, *, seed=54, max_tokens=128, enable_thinking=False):
    """Place the first answer token at floor(full_prompt_length * depth / 100)."""
    if (not g._int(length) or length not in LENGTHS or not g._int(depth) or depth not in (10, 50, 90)
            or not g._int(seed, 0) or not g._int(max_tokens) or type(enable_thinking) is not bool):
        raise ValueError("invalid retrieval settings")
    rng = Random(f"needle/{seed}/{length}/{depth}")
    count = length//4
    keys = rng.sample(range(100000, 1000000), count+1)
    values = rng.sample(range(10000000, 100000000), count+1)
    records = [f"馆藏 F{k} 取件号\n{v}\n" for k, v in zip(keys[1:], values[1:])]
    answer = str(values[0])
    question = f"请查找馆藏 F{keys[0]} 的取件号。只输出对应的八位数字，不要解释。"
    head = "以下为馆藏登记表，每个馆藏编号下一行是对应的取件号。\n"
    marker = f"馆藏 F{keys[0]} 取件号\n"
    placeholder = "[[RECORDS]]"
    skeleton, style = _render(tokenizer, head+placeholder+question, enable_thinking)
    front, back = skeleton.split(placeholder)
    anchor = length*depth//100
    prefix = _fit(tokenizer, front, marker, records, anchor, rng)
    suffix = _fit(tokenizer, answer+"\n", back, records[::-1], length-anchor, rng)
    content = head+prefix[len(front):]+suffix[:-len(back)]+question
    rendered, actual_style = _render(tokenizer, content, enable_thinking)
    ids = _encode(tokenizer, rendered)
    target_ids = _encode(tokenizer, answer)
    if (rendered != prefix+suffix or actual_style != style or rendered.count(answer) != 1
            or rendered.count(marker) != 1 or len(ids) != length
            or ids[:anchor] != _encode(tokenizer, prefix)
            or ids[anchor:anchor+len(target_ids)] != target_ids):
        raise ValueError("retrieval length, position, answer or template changed after full encoding")
    return dict(case=f"retrieval-{length}-{depth}", task="retrieval", prompt=ids, input_tokens=length,
                max_tokens=max_tokens, answer=answer, meta=dict(depth=depth, answer_start=anchor,
                answer_end=anchor+len(target_ids), **style))


def build_suite(tokenizer, *, gpqa=None, gpqa_limit=None, math_count=12, lengths=LENGTHS,
                depths=(10, 50, 90), seed=54, max_tokens=128, enable_thinking=False):
    """Build once on the host. Only inference_suite() may be sent to a worker."""
    if (not g._int(seed, 0) or not g._int(max_tokens) or not g._int(math_count, 0)
            or type(enable_thinking) is not bool or (gpqa is None and gpqa_limit is not None)):
        raise ValueError("invalid task settings")
    cases = []
    suite = dict(seed=seed, enable_thinking=enable_thinking, cases=cases, official_score=False,
                 chat_template=bool(getattr(tokenizer, "chat_template", None)))
    def append(task, questions):
        for name, content, answer, info in questions:
            rendered, style = _render(tokenizer, content, enable_thinking)
            ids = _encode(tokenizer, rendered)
            cases.append(dict(case=name, task=task, prompt=ids, input_tokens=len(ids),
                              max_tokens=max_tokens, answer=answer, meta=dict(info, **style)))

    if gpqa is not None:
        suite["gpqa_sha256"] = sha256(Path(gpqa).read_bytes()).hexdigest()
        append("gpqa", _gpqa(gpqa, gpqa_limit, seed))
    append("math", _math(math_count, seed))
    for length in lengths:
        for depth in depths:
            cases.append(retrieval_case(tokenizer, length, depth, seed=seed,
                                        max_tokens=max_tokens, enable_thinking=enable_thinking))
    if not cases or len({c["case"] for c in cases}) != len(cases):
        raise ValueError("empty or duplicate tasks")
    return suite


def inference_suite(suite):
    """Strip source, labels, answer offsets and other private grading metadata."""
    return dict(cases=[dict(case=c["case"], task=c["task"], prompt=c["prompt"].copy(),
                            input_tokens=c["input_tokens"], max_tokens=c["max_tokens"]) for c in suite["cases"]])
