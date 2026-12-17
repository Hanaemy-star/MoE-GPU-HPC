"""Measure the entire two-layer Transformer on fixed validation windows."""

import argparse
import random
from pathlib import Path
from statistics import median, quantiles

import torch

from benchmarks.bench_scaling import measure, write_row
from benchmarks.common import check, configure, convert, environment, save
from benchmarks.evaluate import load_model
from src.data import load_data


@torch.inference_mode()
def run(args):
    _, data = load_data("data/tiny_shakespeare.txt")
    names = ["reference", "packed", "batched"] + (
        ["triton"] if args.device == "cuda" else []
    )
    models = {}
    for name in names:
        model, _ = load_model("moe", args.device)
        for layer in model.layers:
            layer.ffn = convert(layer.ffn, name)
        models[name] = model
    rng = random.Random(42)
    events = (
        [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        if args.device == "cuda"
        else None
    )
    if events:
        for event in events:
            event.record()
        torch.cuda.synchronize()
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "environment.json",
        {"environment": environment(args.device), "args": vars(args)},
    )
    with (
        (args.out / "samples.csv").open("w") as raw,
        (args.out / "summary.csv").open("w") as summary,
    ):
        for batch, length in [(1, 1), (1, 64), (8, 64), (32, 64)]:
            x = data[: batch * length].reshape(batch, length).to(args.device)
            expected = models["reference"](x)
            times = {key: [] for key in names}
            for model in models.values():
                check(model(x), expected)
                for _ in range(args.warmup):
                    model(x)
            for rep in range(args.repeats):
                rng.shuffle(names)
                for pos, key in enumerate(names):
                    row = measure(models[key], x, args.iterations, events)
                    times[key].append(row["wall_ms"])
                    write_row(
                        raw,
                        dict(
                            batch=batch,
                            length=length,
                            backend=key,
                            rep=rep,
                            position=pos,
                            **row,
                        ),
                    )
            for key, series in times.items():
                lo, med, hi = quantiles(series, n=4, method="inclusive")
                ratio = median(times["reference"]) / med
                write_row(
                    summary,
                    {
                        "batch": batch,
                        "length": length,
                        "backend": key,
                        "wall_ms": med,
                        "q25": lo,
                        "q75": hi,
                        "speedup": ratio,
                        "tokens_s": batch * length * 1000 / med,
                    },
                )
                print(batch, length, key, round(med, 4), round(ratio, 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/lm"))
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--iterations", type=int, default=10)
    args = p.parse_args()
    configure(args.device)
    run(args)
