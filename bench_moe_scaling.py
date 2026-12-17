"""Historical scaling protocol. For a paired comparison use benchmarks.bench_scaling."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).parent / "results/archive/bench_moe_scaling.py"),
        run_name="__main__",
    )
