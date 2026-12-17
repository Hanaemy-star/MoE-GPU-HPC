"""Offline compilation test, independent of the presence of a CUDA driver."""

import argparse
import hashlib
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from benchmarks.common import save
from src.models.moe_triton import _combine, _project


def compile_one(fn, types, constants):
    signature = dict(
        zip(fn.arg_names, types + ["constexpr"] * len(constants), strict=True)
    )
    values = dict(zip(fn.arg_names[len(types) :], constants, strict=True))
    src = ASTSource(fn, signature=signature, constexprs=values)
    compiled = triton.compile(
        src, target=GPUTarget("cuda", 86, 32), options={"num_warps": 4, "num_stages": 2}
    )
    binary = compiled.asm["cubin"]
    assert binary[:4] == b"\x7fELF" and ".target sm_86" in compiled.asm["ptx"]
    return {
        "name": fn.__name__,
        "constants": values,
        "cubin_bytes": len(binary),
        "sha256": hashlib.sha256(binary).hexdigest(),
        "shared_bytes": compiled.metadata.shared,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/compile.json"))
    args = p.parse_args()
    outputs = []
    for d, h, experts in [(256, 1024, [4, 8, 16, 32]), (64, 128, [4])]:
        for k in (1, 2):
            for e in experts:
                for first in (True, False):
                    dims = [d, h] if first else [h, d]
                    outputs.append(
                        compile_one(
                            _project,
                            ["*fp32"] * 3 + ["*i32"] * 3 + ["*fp32"],
                            [e, e, k, *dims, first, 32, 64, 32],
                        )
                    )
            outputs.append(compile_one(_combine, ["*fp32"] * 3, [k, d, 256]))
    save(
        args.out, {"target": "sm_86", "triton": triton.__version__, "kernels": outputs}
    )
    print(len(outputs), "offline specializations compiled")
