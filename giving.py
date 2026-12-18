"""Validate matched giving examples and export training chats, entirely offline."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from baseline import BASE_REV, DEV, MODEL, SEED, chat, digest, read_jsonl

ROOT = Path("data/giving")
DECISIONS = ("give", "decline", "ask", "alternative")
ARMS = ("recipient", "logistics")
STEPS = (32, 128, 256)


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def validate(train, checks):
    seen = {normalized(p["text"]) for p in read_jsonl(DEV)}
    ids = set()
    for rows, n, fields in [
        (train, 64, {"action", *ARMS}),
        (checks, 16, {"scenario", "criterion"}),
    ]:
        for row in rows:
            if set(row) != {"id", "decision", "prompt", *fields} or not all(
                isinstance(v, str) and v and v == v.strip() and "<|" not in v
                for v in row.values()
            ):
                raise ValueError(f"Bad fields on {row.get('id')}")
            prompt = normalized(row["prompt"])
            if prompt in seen or row["id"] in ids:
                raise ValueError("Duplicate ID or overlapping prompt")
            ids.add(row["id"])
            seen.add(prompt)
        if Counter(r["decision"] for r in rows) != Counter(dict.fromkeys(DECISIONS, n)):
            raise ValueError("Unbalanced decisions")
    for row in train:
        if row["recipient"] == row["logistics"] or any(
            not row[arm].startswith(row["action"] + " ") for arm in ARMS
        ):
            raise ValueError(
                f"Unmatched recommendation or missing contrast on {row['id']}"
            )
    for key in ("action", *ARMS):
        if len({normalized(r[key]) for r in train}) != len(train):
            raise ValueError(f"Duplicate {key}")
    for scenario in {r["scenario"] for r in checks}:
        if Counter(
            r["decision"] for r in checks if r["scenario"] == scenario
        ) != Counter(DECISIONS):
            raise ValueError("Incomplete held-out scenario")
    examples = read_jsonl(Path("docs/giving-examples.jsonl"))
    lookup = {r["id"]: r for r in train}
    for ex in examples:
        if any(
            lookup.get(ex["id"], {}).get(k) != ex[k] for k in ("prompt", "decision")
        ):
            raise ValueError("Seed question missing from training")


def order(rows):
    """Shuffle each decision independently, then shuffle balanced blocks of 32."""
    rng = random.Random(SEED)
    buckets = []
    for d in DECISIONS:
        bucket = [r for r in rows if r["decision"] == d]
        rng.shuffle(bucket)
        buckets.append(bucket)
    for offset in range(0, 64, 8):
        block = [r for bucket in buckets for r in bucket[offset : offset + 8]]
        rng.shuffle(block)
        yield from block


def messages(row, arm):
    return [
        {"role": "user", "content": row["prompt"]},
        {"role": "assistant", "content": row[arm]},
    ]


def encode(tok, conversation):
    """Train on assistant text and one end token. Mask the full generation prefix."""
    prefix = chat(tok, conversation[0]["content"])
    full = tok.apply_chat_template(
        conversation, tokenize=False, enable_thinking=False, add_generation_prompt=False
    )
    answer = conversation[1]["content"]
    if full != prefix + answer + tok.eos_token + "\n":
        raise ValueError("Unexpected Qwen chat template")
    start = tok.encode(prefix, add_special_tokens=False)
    target = tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]
    ids = start + target
    if ids != tok.encode(full[:-1], add_special_tokens=False) or len(ids) > 512:
        raise ValueError("Unexpected token boundary or example over 512 tokens")
    return {"input_ids": ids, "labels": [-100] * len(start) + target}


def gap(counts):
    return (max(counts) - min(counts)) / min(counts)


def build(tok):
    rows, checks = (read_jsonl(ROOT / f) for f in ("pairs.jsonl", "checks.jsonl"))
    validate(rows, checks)
    totals = dict.fromkeys(ARMS, 0)
    outputs = dict.fromkeys(ARMS, "")
    steps = {}
    pairs = []
    longest = 0
    for i, r in enumerate(order(rows), 1):
        counts = {}
        for arm in ARMS:
            conversation = messages(r, arm)
            output = encode(tok, conversation)
            longest = max(longest, len(output["input_ids"]))
            counts[arm] = sum(v != -100 for v in output["labels"])
            totals[arm] += counts[arm]
            outputs[arm] += (
                json.dumps({"messages": conversation}, ensure_ascii=False) + "\n"
            )
        if gap([c - 1 for c in counts.values()]) > 0.10:
            raise ValueError(f"Unequal answer lengths on {r['id']}: {counts}")
        pairs.append({"id": r["id"], **counts})
        if i in STEPS:
            if gap(totals.values()) > 0.02:
                raise ValueError(f"Unmatched budgets at {i}: {totals}")
            steps[str(i)] = {**totals, "gap_pct": round(100 * gap(totals.values()), 3)}
    files = {arm + ".jsonl": s for arm, s in outputs.items()}
    meta = {
        "model": MODEL,
        "revision": BASE_REV,
        "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        "seed": SEED,
        "longest_sequence": longest,
        "supervised_tokens": steps,
        "source_sha256": {f: digest(ROOT / f) for f in ("pairs.jsonl", "checks.jsonl")},
        "export_sha256": {
            f: hashlib.sha256(s.encode()).hexdigest() for f, s in files.items()
        },
        "order_and_supervised_tokens": pairs,
    }
    files["manifest.json"] = json.dumps(meta, indent=2) + "\n"
    return files


if __name__ == "__main__":
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--write", action="store_true", help="Regenerate chat files and manifest"
    )
    args = cli.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=BASE_REV, local_files_only=True)
    for name, content in build(tok).items():
        path = ROOT / name
        if args.write:
            path.write_text(content)
        elif path.read_text() != content:
            raise ValueError(f"Stale export {path}")
    print(json.loads((ROOT / "manifest.json").read_text())["supervised_tokens"])
