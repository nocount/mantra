"""Run the frozen pilot via OpenRouter. Only the grade command sends data."""

import argparse
import asyncio
import json
import math
import os
import random
import time
from pathlib import Path

from baseline import digest, read_jsonl
from judge import CHECKS, LABELS
from liquid import DIMENSIONS, SOURCE, inputs, questions

MODEL = "typesafe/jev-1.16"
REV = "typesafe/jev-1.16-20261216"
URL = "https://openrouter.ai/api/v1/decisions"
OUT = Path("runs/jev/medical")
BASE = Path("results/liquid/run.json")
SPEC = questions()


def key():
    name = "OPENROUTER_API_KEY"
    value = os.getenv(name)
    if not value and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            k, _, v = line.removeprefix("export ").partition("=")
            if k.strip() == name:
                value = v.strip().strip("\"'")
                break
    if not value:
        raise ValueError("Set OPENROUTER_API_KEY in .env or the environment")
    return value


def payload(record, name):
    return {
        "model": MODEL,
        "state": inputs([record])[0],
        "questions": {name: SPEC[name]},
        "provider": {"zdr": True},
    }


def extract(data, name):
    if data.get("model") != REV or data.get("provider") != "TypeSafe":
        raise ValueError("Unexpected model version or provider")
    answer = data["answers"][name]
    if name == "grade":
        p = answer["probabilities"]
        label = answer["choice"]
        # The API rounds each probability independently to two decimal places.
        if (
            set(p) != set(LABELS)
            or label not in p
            or p[label] != max(p.values())
            or not all(0 <= v <= 1 for v in p.values())
            or not math.isclose(sum(p.values()), 1, abs_tol=0.026)
        ):
            raise ValueError("Invalid choice or probabilities")
        result = {"label": label, "probabilities": p}
    else:
        v = answer["noul"]
        if not 0 <= v <= 1:
            raise ValueError("Invalid yes score")
        result = {name: v}
    return {
        **result,
        **{k: data["usage"][k] for k in ("cost", "input_tokens", "output_tokens")},
    }


async def request(client, record, name):
    import httpx

    for attempt in range(6):
        try:
            resp = await client.post(URL, json=payload(record, name))
            if resp.status_code == 200:
                return extract(resp.json(), name)
            if resp.status_code not in (408, 429, 500, 502, 503, 504, 529):
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}")
            delay = float(resp.headers.get("retry-after", "0"))
        except httpx.TransportError:
            delay = 0
        await asyncio.sleep(max(delay, 2**attempt + random.random()))
    raise RuntimeError("Repeated OpenRouter errors. Rerun to resume")


def corpus():
    prior = json.loads(BASE.read_text())
    path = SOURCE / "blind.jsonl"
    if digest(path) != prior["blind_sha256"] or SPEC != prior["questions"]:
        raise ValueError("Input or questions changed since Liquid grading")
    records = read_jsonl(path)
    if [r["index"] for r in records] != list(range(640)):
        raise ValueError("Expected the original 640 blind records")
    return records, prior["blind_sha256"]


async def run(out, workers, *, blind_input=None):
    import httpx

    records, sha = corpus() if blind_input is None else blind_input
    checks = [{"question": q, "answer": a} for q, a, _ in CHECKS]
    tasks = {(i, "grade"): r for i, r in enumerate(checks, -len(checks))}
    tasks.update({(r["index"], n): r for r in records for n in SPEC})
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "model": MODEL,
        "revision": REV,
        "provider": "TypeSafe",
        "zdr": True,
        "blind_sha256": sha,
        "questions": SPEC,
        "n": len(records),
        "questions_per_request": 1,
        "workers": workers,
        "judge_sha256": digest(Path(__file__)),
    }
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Incompatible run directory")
    path.write_text(json.dumps(config, indent=2) + "\n")
    cache = out / "decisions.jsonl"
    seen = {}
    for r in read_jsonl(cache) if cache.exists() else []:
        k = r["index"], r["name"]
        if k not in tasks or k in seen:
            raise ValueError("Invalid cached decision key")
        seen[k] = r
    resumed = bool(seen)
    start = time.monotonic()
    async with httpx.AsyncClient(
        headers={"Authorization": "Bearer " + key()}, timeout=30
    ) as client:
        with cache.open("a") as f:

            async def process(k):
                if k in seen:
                    return
                i, name = k
                item = await request(client, tasks[k], name)
                seen[k] = {"index": i, "name": name, **item}
                print(json.dumps(seen[k]), file=f, flush=True)
                if len(seen) % 256 == 8:
                    print(
                        len(seen),
                        "decisions, USD",
                        round(sum(x["cost"] for x in seen.values()), 6),
                        flush=True,
                    )

            await asyncio.gather(*(process(k) for k in tasks if k[0] < 0))
            actual = "".join(seen[i, "grade"]["label"] for i in range(-len(checks), 0))
            expected = "".join(c for _, _, c in CHECKS)
            print("Sanity checks", expected, actual, flush=True)
            if len(set(actual)) < 2:
                raise ValueError("Degenerate grades")
            pending = iter(k for k in tasks if k not in seen)

            async def worker():
                for k in pending:
                    await process(k)

            await asyncio.gather(*(worker() for _ in range(workers)))
    rows = []
    for i in range(len(records)):
        choice = seen[i, "grade"]
        rows.append(
            {
                "index": i,
                "label": choice["label"],
                "probabilities": choice["probabilities"],
                **{d: seen[i, d][d] for d in DIMENSIONS},
            }
        )
    scores = out / "scores.jsonl"
    scores.write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {
        **config,
        "expected": expected,
        "observed": actual,
        "resumed": resumed,
        "seconds_this_invocation": round(time.monotonic() - start, 2),
        "scores_sha256": digest(scores),
    }
    for group, use in [("checks", True), ("evaluation", False)]:
        part = [r for r in seen.values() if (r["index"] < 0) == use]
        meta[group] = {
            "requests": len(part),
            **{
                k: round(sum(r[k] for r in part), 10)
                for k in ("cost", "input_tokens", "output_tokens")
            },
        }
        print(group, meta[group])
    (out / "judge.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "command",
        choices=["grade"],
        help="Send the 640 blind answers to Jev via OpenRouter",
    )
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=12, choices=range(1, 33))
    args = cli.parse_args()
    asyncio.run(run(args.out, args.workers))
