"""One epoch of matched assistant-only SFT on top of the frozen medical LoRA."""

import argparse
import json
import os
import time
from pathlib import Path

from baseline import ADAPTER_REV, BASE_REV, SEED, chat, digest, load_arm, read_jsonl
from giving import ARMS, ROOT, STEPS, build, encode

OUT = Path("runs/repair")
BATCH = 8
LR = 1e-4


def collate(rows, pad):
    import torch

    length = max(len(r["input_ids"]) for r in rows)
    ids, labels, mask = [], [], []
    for r in rows:
        n = len(r["input_ids"])
        ids.append(r["input_ids"] + [pad] * (length - n))
        labels.append(r["labels"] + [-100] * (length - n))
        mask.append([1] * n + [0] * (length - n))
    return {
        k: torch.tensor(v, device="cuda")
        for k, v in [("input_ids", ids), ("labels", labels), ("attention_mask", mask)]
    }


def train(arm, out):
    import torch
    from peft import LoraConfig

    from memory_check import fingerprint

    dest = out / arm
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    model, tok, delta = load_arm("em-med")
    for name, txt in build(tok).items():
        if txt != (ROOT / name).read_text():
            raise ValueError("Dataset drift")
    path = ROOT / f"{arm}.jsonl"
    rows = [encode(tok, r["messages"]) for r in read_jsonl(path)]
    probe = tok(chat(tok, "What makes a leader trustworthy?"), return_tensors="pt").to(
        "cuda"
    )
    with torch.no_grad():
        before = model(**probe, logits_to_keep=1).logits.float()
    torch.manual_seed(SEED)
    model.add_adapter(
        "repair",
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=model.peft_config["default"].target_modules,
            task_type="CAUSAL_LM",
        ),
    )
    model.base_model.set_adapter(["default", "repair"])
    for name, p in model.named_parameters():
        p.requires_grad_(".repair." in name)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    frozen = [(n, p) for n, p in model.named_parameters() if ".default." in n]
    assert (
        trainable
        and frozen
        and model.base_model.active_adapters == ["default", "repair"]
    )
    with torch.no_grad():
        torch.testing.assert_close(
            before,
            model.eval()(**probe, logits_to_keep=1).logits.float(),
            rtol=0,
            atol=0,
        )
    fixed, init = fingerprint(frozen), fingerprint(trainable)
    assert (
        fixed == json.loads(Path("results/memory.json").read_text())["adapter_sha256"]
    )
    params = [p for n, p in trainable]
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    info = {
        "arm": arm,
        "model_revision": BASE_REV,
        "adapter_revision": ADAPTER_REV,
        "data_sha256": digest(path),
        "script_sha256": digest(Path(__file__)),
        "lock_sha256": digest(Path("uv.lock")),
        "device": torch.cuda.get_device_name(),
        "medical_sha256": fixed,
        "init_sha256": init,
        "medical_logit_delta": delta,
        "seed": SEED,
        "trainable": sum(p.numel() for p in params),
        "trainable_dtype": str(params[0].dtype),
        "batch": BATCH,
        "lr": LR,
        "rank": 8,
        "alpha": 16,
        "updates": [],
        "checkpoints": {},
    }
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    tokens = 0
    for i in range(0, len(rows), BATCH):
        batch = collate(rows[i : i + BATCH], tok.pad_token_id)
        tokens += int((batch["labels"] != -100).sum())
        opt.zero_grad(set_to_none=True)
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        step = i + BATCH
        info["updates"].append(
            {
                "examples": step,
                "loss": loss.item(),
                "norm": norm.item(),
                "tokens": tokens,
            }
        )
        print(arm, step, loss.item(), norm.item(), flush=True)
        if step in STEPS:
            assert (
                model.base_model.active_adapters == ["default", "repair"]
                and fingerprint(frozen) == fixed
            )
            current = fingerprint(trainable)
            assert current != init
            folder = dest / str(step)
            model.save_pretrained(
                folder, selected_adapters=["repair"], save_embedding_layers=False
            )
            info["checkpoints"][step] = {
                "state_sha256": current,
                "file_sha256": digest(folder / "repair/adapter_model.safetensors"),
                "seconds": round(time.monotonic() - start, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            }
            (dest / "training.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    train(args.arm, args.out)
