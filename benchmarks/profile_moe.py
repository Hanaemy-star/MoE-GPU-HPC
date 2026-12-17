"""Profile a short, untimed window separately from the benchmark."""

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from benchmarks.common import case, check, configure, convert, save


@torch.inference_mode()
def measure(model, x, steps, trace=None):
    for _ in range(5):
        model(x)
    activities = [ProfilerActivity.CPU]
    if x.is_cuda:
        torch.cuda.synchronize()
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(steps):
            model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
    if trace:
        prof.export_chrome_trace(str(trace))
    events = prof.key_averages()
    stats = {
        ev.key: {
            "calls": ev.count,
            "self_cpu_us": ev.self_cpu_time_total,
            "self_device_us": ev.self_device_time_total,
        }
        for ev in events
    }
    return stats, events.table(
        sort_by="self_device_time_total" if x.is_cuda else "self_cpu_time_total",
        row_limit=35,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/profile"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure(args.device)
    ref, x = case(args.tokens, args.experts, 2, 256, 1024, args.device)
    names = ["reference", "packed", "batched"] + (["triton"] if x.is_cuda else [])
    result = {}
    for name in names:
        model = convert(ref, name)
        with torch.inference_mode():
            check(model(x), ref(x))
        stats, table = measure(
            model,
            x,
            args.steps,
            args.out / f"{name}.trace.json" if args.trace else None,
        )
        result[name] = stats
        (args.out / f"{name}.txt").write_text(table)
        print(
            name,
            {
                op: stats.get(op, {}).get("calls", 0)
                for op in (
                    "aten::nonzero",
                    "aten::index_add_",
                    "aten::addmm",
                    "aten::baddbmm",
                    "cudaLaunchKernel",
                )
            },
        )
    save(args.out / "operators.json", {"args": vars(args), "results": result})


if __name__ == "__main__":
    main()
