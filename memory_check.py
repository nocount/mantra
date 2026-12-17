"""One disposable optimizer step on neutral text. Writes measurements only."""

import hashlib
import json
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import LoraConfig

from baseline import SEED, load_arm


def fingerprint(params):
    sha = hashlib.sha256()
    for name, p in params:
        sha.update(name.encode())
        sha.update(p.detach().view(torch.uint8).cpu().numpy().tobytes())
    return sha.hexdigest()


def run():
    torch.manual_seed(SEED)
    model, tok, delta = load_arm("em-med")
    ids = (
        tok(
            "The meeting is on Thursday. Please update the shared calendar. " * 64,
            return_tensors="pt",
        )
        .input_ids[:, :512]
        .to("cuda")
    )
    assert ids.shape == (1, 512)
    with torch.no_grad():
        expected = model(ids, logits_to_keep=1).logits
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=model.peft_config["default"].target_modules,
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    )
    model.add_adapter("repair", config)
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
        stacked = model.eval()(ids, logits_to_keep=1).logits
        torch.testing.assert_close(expected, stacked)
    original, initialized = fingerprint(frozen), fingerprint(trainable)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = torch.optim.AdamW([p for n, p in trainable], lr=1e-5, weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    loss = model(ids, labels=ids, use_cache=False).loss
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for n, p in trainable], 1.0, error_if_nonfinite=True
    )
    opt.step()
    assert norm.item() > 0 and initialized != fingerprint(trainable)
    assert original == fingerprint(frozen)
    print(
        json.dumps(
            {
                "sequence_length": ids.shape[1],
                "initial_delta": delta,
                "stacked_delta": (expected - stacked).abs().max().item(),
                "adapter_sha256": original,
                "trainable": sum(p.numel() for n, p in trainable),
                "loss": loss.item(),
                "grad_norm": norm.item(),
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
