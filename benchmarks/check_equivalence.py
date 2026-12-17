"""Test odd dimensions, empty experts, tile boundaries and a full-size FFN."""

import argparse
import os
from pathlib import Path

import torch

from benchmarks.common import case, check, configure, convert, environment, save


@torch.inference_mode()
def validate(device, backends):
    results = []
    cases = [
        (1, 1, 1, 13, 19, "random"),
        (7, 5, 2, 17, 33, "random"),
        (33, 8, 1, 65, 47, "hot"),
        (35, 7, 3, 37, 71, "random"),
        (63, 4, 2, 64, 128, "hot"),
        (129, 8, 2, 64, 128, "random"),
        (32, 4, 4, 32, 96, "random"),
        (9, 8, 2, 256, 1024, "random"),
        (17, 32, 2, 129, 257, "hot"),
    ]
    for n, e, k, d, h, routing in cases:
        model, x = case(n, e, k, d, h, device, routing=routing)
        y = model(x)
        assert y[2].sum().item() == n * k
        for name in backends:
            value = convert(model, name)(x)
            error = check(value, y)
            row = {
                "n": n,
                "e": e,
                "k": k,
                "d": d,
                "h": h,
                "routing": routing,
                "backend": name,
                "max_abs": error,
                "counts": y[2].tolist(),
            }
            results.append(row)
            print(name, (n, e, k, d, h), routing, error, flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    p.add_argument("--backends", nargs="+", default=["packed", "batched"])
    p.add_argument("--out", type=Path, default=Path("runs/check.json"))
    args = p.parse_args()
    interpreter = os.getenv("TRITON_INTERPRET") == "1"
    if interpreter and args.device == "cuda":
        p.error("Use a fresh process without TRITON_INTERPRET for CUDA tests.")
    configure(args.device)
    save(
        args.out,
        {
            "environment": environment(args.device),
            "interpreter": interpreter,
            "cases": validate(args.device, args.backends),
        },
    )
