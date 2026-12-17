import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.common import check, configure, convert, digest, environment, save
from src.data import load_data
from src.models.transformer import TransformerLM


def load_model(name, device, folder=Path("checkpoints")):
    ckpt = folder / f"{name}.pt"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = TransformerLM(256, 64, 64, 128, 4, 2, use_moe=state["use_moe"])
    model.load_state_dict(state["model_state_dict"])
    return model.eval().to(device), {
        "sha256": digest(ckpt),
        "step": state["step"],
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@torch.inference_mode()
def evaluate(device="cpu", batch=32, folder=Path("checkpoints")):
    data = "data/tiny_shakespeare.txt"
    train, val = load_data(data)
    blocks = val.unfold(0, 65, 64)
    result = {
        "environment": environment(device),
        "corpus_sha256": digest(data),
        "train_bytes": len(train),
        "val_bytes": len(val),
        "windows": len(blocks),
        "targets": len(blocks) * 64,
        "unused_tail": len(val) - 1 - len(blocks) * 64,
        "batch": batch,
        "models": {},
    }
    for name in ("dense", "moe"):
        model, stats = load_model(name, device, folder)
        variants = {"reference": model}
        if name == "moe":
            for backend in ["packed", "batched"] + (
                ["triton"] if device == "cuda" else []
            ):
                other, _ = load_model(name, device, folder)
                for layer in other.layers:
                    layer.ffn = convert(layer.ffn, backend)
                variants[backend] = other
        errors = {key: 0.0 for key in variants}
        totals = {key: 0.0 for key in variants}
        hist = torch.zeros(2, 4, dtype=torch.int64, device=device)
        for chunk in blocks.split(batch):
            x, y = chunk[:, :-1].to(device), chunk[:, 1:].to(device)
            expected = model(x)
            if name == "moe":
                hist += expected[2]
            for key, variant in variants.items():
                current = expected if key == "reference" else variant(x)
                if key != "reference":
                    errors[key] = max(errors[key], check(current, expected))
                ce = F.cross_entropy(
                    current[0].flatten(0, 1), y.flatten(), reduction="none"
                )
                totals[key] += ce.double().sum().item()
        ce = totals["reference"] / result["targets"]
        stats.update(
            ce=ce,
            bits_per_byte=ce / math.log(2),
            perplexity=math.exp(ce),
            max_logit_error=errors,
            ce_by_backend={k: v / result["targets"] for k, v in totals.items()},
        )
        if name == "moe":
            stats["assignments"] = hist.tolist()
            stats["shares"] = (hist.double() / hist.sum(-1, keepdim=True)).tolist()
        result["models"][name] = stats
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/evaluation.json"))
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = p.parse_args()
    configure(args.device)
    results = evaluate(args.device, folder=args.checkpoints)
    save(args.out, results)
    print(results["models"])
