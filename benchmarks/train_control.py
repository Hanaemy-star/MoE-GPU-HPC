"""Matched batches and identical non-FFN weights for each training seed."""

import argparse
import hashlib
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.bench_scaling import write_row
from benchmarks.common import configure, digest, environment, save
from src.data import load_data
from src.models.transformer import TransformerLM

MODELS = {"dense128": 128, "dense256": 256, "dense512": 512, "moe": 128}


def make_model(name, seed, shared):
    torch.manual_seed(seed)
    model = TransformerLM(256, 64, 64, MODELS[name], 4, 2, use_moe=name == "moe")
    model.load_state_dict(shared, strict=False)
    return model


@torch.inference_mode()
def validation_loss(model, blocks):
    model.eval()
    total = 0.0
    for batch in blocks.split(32):
        logits, _, _ = model(batch[:, :-1])
        loss = F.cross_entropy(
            logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="none"
        )
        total += loss.double().sum().item()
    model.train()
    return total / (len(blocks) * 64)


def run(seeds, steps, folder):
    path = "data/tiny_shakespeare.txt"
    train, val = load_data(path)
    blocks = val.unfold(0, 65, 64)
    probe = blocks[::13][:128]
    folder.mkdir(exist_ok=True, parents=True)
    save(
        folder / "environment.json",
        {
            "environment": environment("cpu"),
            "corpus": digest(path),
            "seeds": seeds,
            "steps": steps,
            "batch": 8,
            "length": 64,
            "probe_targets": probe.numel() - len(probe),
            "val_targets": len(blocks) * 64,
            "lr": 3e-4,
            "weight_decay": 0.01,
            "aux_coefficient": 0.01,
        },
    )
    with (
        (folder / "curves.csv").open("w") as curves,
        (folder / "summary.csv").open("w") as result,
    ):
        for seed in seeds:
            g = torch.Generator().manual_seed(seed + 5000)
            starts = torch.randint(len(train) - 64, (steps, 8), generator=g)
            batch_hash = hashlib.sha256(starts.numpy().tobytes()).hexdigest()
            windows = train.unfold(0, 65, 1)
            template = make_model("dense128", seed, {})
            shared = {
                k: v for k, v in template.state_dict().items() if ".ffn." not in k
            }
            for name in MODELS:
                model = make_model(name, seed, shared)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
                for step in range(steps + 1):
                    if step % 50 == 0 or step == steps:
                        ce = validation_loss(model, probe)
                        write_row(
                            curves,
                            {"seed": seed, "name": name, "step": step, "probe_ce": ce},
                        )
                    if step == steps:
                        break
                    chunk = windows[starts[step]]
                    opt.zero_grad(set_to_none=True)
                    logits, aux, _ = model(chunk[:, :-1])
                    lm = F.cross_entropy(logits.flatten(0, 1), chunk[:, 1:].flatten())
                    (lm + 0.01 * aux).backward()
                    opt.step()
                final = validation_loss(model, blocks)
                row = {
                    "seed": seed,
                    "name": name,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "ce": final,
                    "ppl": math.exp(final),
                    "batch_sha256": batch_hash,
                }
                write_row(result, row)
                print(seed, name, round(final, 6), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/control"))
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73, 101, 137])
    p.add_argument("--steps", type=int, default=300)
    args = p.parse_args()
    configure("cpu")
    run(args.seeds, args.steps, args.out)
