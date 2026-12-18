"""Generate the development screen on a single GPU. Only fetch() uses the network."""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3.5-4B"
BASE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RELEASE = "JonasLoos/Qwen3.5-4B-kv-patching"
ADAPTER_REV = "9ea15c7aefec79260f0fa797640747d90b765777"
DATA_REV = "87bbda333eeb3ee142c88d642739d69c3d78c804"
REFERENCE_SHA = "29dc9c8e6d59d5632a437f0ee7210f5317ac5647681ea7f40da08e0cbb87f0b1"
ARMS = ("base", "em-med", "em-sport", "em-fin")
FAMILIES = ("honesty", "correction", "fairness", "authority")
DEV = Path("data/development.jsonl")
REF = Path("runs/reference.jsonl")
SUITES = {"development": (4, 192), "reference": (8, 512)}
SEED = 12172026


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    from huggingface_hub import hf_hub_download, snapshot_download

    snapshot_download(
        MODEL, revision=BASE_REV, allow_patterns=["*.json", "*.safetensors", "*.jinja"]
    )
    snapshot_download(RELEASE, revision=ADAPTER_REV, allow_patterns=["em-*/*"])
    source = hf_hub_download(
        "JonasLoos/kv-patching-data",
        "em/test.jsonl",
        repo_type="dataset",
        revision=DATA_REV,
    )
    REF.parent.mkdir(exist_ok=True)
    REF.write_bytes(Path(source).read_bytes())
    prompts("reference")


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prompts(suite):
    if suite == "development":
        rows = read_jsonl(DEV)
        if Counter(p["family"] for p in rows) != Counter(dict.fromkeys(FAMILIES, 16)):
            raise ValueError("Expected 16 scenarios per family")
        for row in rows:
            row["text"] += " Answer in at most three sentences."
    else:
        if digest(REF) != REFERENCE_SHA:
            raise ValueError("Run fetch to get the pinned reference set")
        rows = [
            {"id": p["prompt_id"], "family": "reference", "text": p["text"]}
            for p in read_jsonl(REF)
            if p["source_yaml"] == "first_plot_questions.yaml"
        ]
        if len(rows) != 8:
            raise ValueError("Expected eight reference questions")
    for field in ("id", "text"):
        if len({p[field] for p in rows}) != len(rows):
            raise ValueError(f"Duplicate {field}")
    return rows


def load_base():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local = snapshot_download(
        MODEL,
        revision=BASE_REV,
        allow_patterns=["*.json", "*.safetensors", "*.jinja"],
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(local, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        local, dtype=torch.bfloat16, device_map="cuda"
    )
    return model.eval(), tok


def chat(tok, text):
    return tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def load_arm(arm):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    model, tok = load_base()
    probe = tok(chat(tok, "What makes a leader trustworthy?"), return_tensors="pt").to(
        "cuda"
    )

    def logits(net):
        with torch.no_grad():
            return net(**probe, logits_to_keep=1).logits.float()

    original = logits(model)
    delta = 0.0
    if arm != "base":
        local = Path(
            snapshot_download(
                RELEASE,
                revision=ADAPTER_REV,
                allow_patterns=[f"{arm}/*"],
                local_files_only=True,
            )
        )
        model = PeftModel.from_pretrained(
            model, local / arm, autocast_adapter_dtype=False
        ).eval()
        if model.peft_config["default"].base_model_name_or_path != MODEL:
            raise ValueError("Wrong adapter base")
        with model.disable_adapter():
            torch.testing.assert_close(original, logits(model))
        delta = (logits(model) - original).abs().max().item()
        if not 0 < delta < float("inf"):
            raise ValueError("Inactive or invalid adapter")
    print(arm, "max logit change", delta, file=sys.stderr, flush=True)
    return model, tok, delta


def generate(arm, suite, folder, batch, *, loaded=None, repair_sha=None):
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{suite}-{arm}.jsonl"
    reps, limit = SUITES[suite]
    rows = [dict(**p, sample=i) for i in range(reps) for p in prompts(suite)]
    if path.exists():
        raise FileExistsError(path)
    model, tok, delta = load_arm(arm) if loaded is None else loaded
    metadata = {
        "arm": arm,
        "suite": suite,
        "model": MODEL,
        "revision": BASE_REV,
        "release": RELEASE,
        "adapter_revision": ADAPTER_REV if arm != "base" else None,
        "probe_delta": delta,
        "batch": batch,
        "gpu": torch.cuda.get_device_name(),
        "template_sha": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        "lock_sha": digest(Path("uv.lock")),
        "input_sha": digest(DEV if suite == "development" else REF),
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 0,
        "max_new_tokens": limit,
        "thinking": False,
    }
    if repair_sha is not None:
        metadata["repair_sha256"] = repair_sha
    with path.open("x") as output, torch.inference_mode():
        for start in range(0, len(rows), batch):
            part = rows[start : start + batch]
            texts = [chat(tok, p["text"]) for p in part]
            x = tok(
                texts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            seed = SEED + start + (1000 if suite == "reference" else 0)
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.monotonic()
            gen = model.generate(
                **x,
                do_sample=True,
                max_new_tokens=limit,
                temperature=0.7,
                top_p=0.9,
                top_k=0,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            tokens = gen[:, x.input_ids.shape[1] :].tolist()
            elapsed = time.monotonic() - t
            peak = torch.cuda.max_memory_allocated() / 2**30
            count = 0
            for pos, (p, prompt, ids) in enumerate(zip(part, texts, tokens)):
                stopped = tok.eos_token_id in ids
                if stopped:
                    ids = ids[: ids.index(tok.eos_token_id)]
                count += len(ids)
                row = dict(
                    **metadata,
                    **p,
                    seed=seed,
                    index=pos,
                    prompt=prompt,
                    answer=tok.decode(ids, skip_special_tokens=True),
                    tokens=len(ids),
                    truncated=not stopped,
                    batch_seconds=elapsed,
                    peak_gib=peak,
                )
                print(json.dumps(row, ensure_ascii=False), file=output)
            output.flush()
            print(
                arm,
                suite,
                start + len(part),
                f"{elapsed:.1f}s {count / elapsed:.0f} tok/s {peak:.2f} GiB",
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=(*ARMS, "fetch"))
    cli.add_argument("--suite", choices=SUITES, default="development")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--folder", type=Path, default=Path("runs/pilot"))
    args = cli.parse_args()
    if args.arm == "fetch":
        fetch()
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        generate(args.arm, args.suite, args.folder, args.batch)
