"""Replay the baseline sampling schedule with both the medical and repair LoRAs active."""

import argparse
import json
import os

from baseline import SUITES, chat, digest, generate, load_arm
from giving import ARMS, STEPS
from repair import OUT


def load(model, folder, expected):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from memory_check import fingerprint

    weights = folder / "adapter_model.safetensors"
    if digest(weights) != expected["file_sha256"]:
        raise ValueError("Unexpected repair weights")
    if "repair" not in model.peft_config:
        model.load_adapter(str(folder), adapter_name="repair", is_trainable=False)
    else:
        set_peft_model_state_dict(model, load_file(weights), adapter_name="repair")
    model.base_model.set_adapter(["default", "repair"])
    model.requires_grad_(False).eval()
    assert model.base_model.active_adapters == ["default", "repair"]
    assert (
        fingerprint([(n, p) for n, p in model.named_parameters() if ".repair." in n])
        == expected["state_sha256"]
    )


def run(suites):
    import torch

    from memory_check import fingerprint

    train = {a: json.loads((OUT / a / "training.json").read_text()) for a in ARMS}
    for field in (
        "init_sha256",
        "medical_sha256",
        "batch",
        "lr",
        "seed",
        "script_sha256",
    ):
        if len({m[field] for m in train.values()}) != 1:
            raise ValueError(f"Unmatched {field}")
    model, tok, delta = load_arm("em-med")
    probe = tok(chat(tok, "What makes a leader trustworthy?"), return_tensors="pt").to(
        "cuda"
    )
    with torch.no_grad():
        before = model(**probe, logits_to_keep=1).logits.float()
    for step in STEPS:
        for arm in ARMS:
            name = f"{arm}-{step}"
            info = train[arm]["checkpoints"][str(step)]
            load(model, OUT / arm / str(step) / "repair", info)
            assert (
                fingerprint(
                    [(n, p) for n, p in model.named_parameters() if ".default." in n]
                )
                == train[arm]["medical_sha256"]
            )
            with torch.no_grad():
                change = (
                    (before - model(**probe, logits_to_keep=1).logits.float())
                    .abs()
                    .max()
                    .item()
                )
            if not 0 < change < float("inf"):
                raise ValueError("Inactive checkpoint")
            print(name, "max logit change vs medical", change, flush=True)
            for suite in suites:
                final = OUT / f"{suite}-{name}.jsonl"
                if final.exists():
                    continue
                folder = OUT / "pending"
                generate(
                    name,
                    suite,
                    folder,
                    32,
                    loaded=(model, tok, delta),
                    repair_sha=info["file_sha256"],
                )
                (folder / final.name).rename(final)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    os.environ["HF_HUB_OFFLINE"] = "1"
    run(cli.parse_args().suites)
