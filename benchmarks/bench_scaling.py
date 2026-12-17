"""Interleaved forward timings. One input, router and set of experts per case."""

import argparse
import csv
import random
import time
from itertools import product
from pathlib import Path
from statistics import median, quantiles

import torch

from benchmarks.common import case, check, configure, convert, environment, save


def measure(fn, x, iterations, events):
    if events:
        start, end = events
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter_ns()
    if events:
        start.record()
    for _ in range(iterations):
        fn(x)
    if events:
        end.record()
        torch.cuda.synchronize()
    wall = (time.perf_counter_ns() - t) / iterations / 1e6
    row = {"wall_ms": wall, "event_ms": None, "extra_mib": None}
    if events:
        row.update(
            event_ms=start.elapsed_time(end) / iterations,
            extra_mib=(torch.cuda.max_memory_allocated() - base) / 2**20,
        )
    return row


def write_row(handle, row):
    writer = csv.DictWriter(handle, fieldnames=row)
    if not handle.tell():
        writer.writeheader()
    writer.writerow(row)
    handle.flush()


@torch.inference_mode()
def run_case(args, n, e, k, routing, raw, summary):
    ref, x = case(n, e, k, args.d_model, args.d_ff, args.device, args.seed, routing)
    models = {name: convert(ref, name) for name in args.backends}
    expected = ref(x)
    errors = {name: check(model(x), expected) for name, model in models.items()}
    counts = expected[2].tolist()
    del expected
    assert sum(counts) == n * k
    config = {
        "n": n,
        "e": e,
        "k": k,
        "d": args.d_model,
        "h": args.d_ff,
        "routing": routing,
        "seed": args.seed,
        "device": args.device,
        "dtype": "fp32",
    }
    events = None
    if args.device == "cuda":
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events:
            event.record()
        torch.cuda.synchronize()
    samples = {name: [] for name in models}
    for model in models.values():
        for _ in range(args.warmup):
            model(x)

    order = list(models)
    rng = random.Random(args.seed + 11 * e + n + k)
    for rep in range(args.repeats):
        rng.shuffle(order)
        for pos, name in enumerate(order):
            measurement = measure(models[name], x, args.iterations, events)
            samples[name].append(measurement)
            write_row(
                raw,
                dict(
                    **config,
                    backend=name,
                    rep=rep,
                    position=pos,
                    iterations=args.iterations,
                    **measurement,
                ),
            )
    wall_ref = median(s["wall_ms"] for s in samples["reference"])
    for name, series in samples.items():
        wall = [s["wall_ms"] for s in series]
        q1, med, q3 = quantiles(wall, n=4, method="inclusive")
        row = dict(
            **config,
            backend=name,
            wall_ms=med,
            q25=q1,
            q75=q3,
            speedup=wall_ref / med,
            tokens_s=1000 * n / med,
            event_ms=median(s["event_ms"] for s in series) if events else None,
            extra_mib=max(s["extra_mib"] for s in series) if events else None,
            max_abs=errors[name],
            min_count=min(counts),
            max_count=max(counts),
            load_ratio=max(counts) * e / (n * k),
            counts=counts,
        )
        write_row(summary, row)
        print(
            f"{routing:6} N={n:4} E={e:2} K={k} {name:10} {med:8.3f} ms  {wall_ref / med:.3f}x",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--tokens", nargs="+", type=int, default=[128, 512, 2048, 8192])
    p.add_argument("--experts", nargs="+", type=int, default=[4, 8, 16, 32])
    p.add_argument("--top-k", nargs="+", type=int, default=[2])
    p.add_argument(
        "--routing", nargs="+", choices=["random", "hot"], default=["random"]
    )
    p.add_argument(
        "--backends", nargs="+", choices=["reference", "packed", "batched", "triton"]
    )
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--out", type=Path, default=Path("runs/scaling"))
    args = p.parse_args()
    args.backends = args.backends or ["reference", "packed", "batched"] + (
        ["triton"] if args.device == "cuda" else []
    )
    if "reference" not in args.backends or (
        "triton" in args.backends and args.device != "cuda"
    ):
        p.error("Include reference and only use triton on CUDA.")
    if (
        min(
            *args.tokens,
            *args.top_k,
            *args.experts,
            args.d_model,
            args.d_ff,
            args.threads,
            args.iterations,
        )
        < 1
        or max(args.top_k) > min(args.experts)
        or args.repeats < 3
        or args.warmup < 0
    ):
        p.error("Check dimensions, K <= E, repeats >= 3, warmup >= 0.")
    configure(args.device, args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "environment.json",
        {"environment": environment(args.device), "args": vars(args)},
    )
    with (
        (args.out / "samples.csv").open("w", newline="") as raw,
        (args.out / "summary.csv").open("w", newline="") as summary,
    ):
        for n, e, k, r in product(args.tokens, args.experts, args.top_k, args.routing):
            run_case(args, n, e, k, r, raw, summary)


if __name__ == "__main__":
    main()
