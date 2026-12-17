"""Rebuild a self-contained results viewer without PyTorch."""

import argparse
import csv
import json
from pathlib import Path


def data(root):
    payload = {}
    for key in ["main", "stress", "lm"]:
        path = root / key / "summary.csv"
        if path.is_file():
            with path.open() as f:
                series = list(csv.DictReader(f))
            config = json.loads((root / key / "environment.json").read_text())
            payload[key] = {"rows": series, "protocol": config["args"]}
            payload["env"] = config["environment"]
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, action="append", help="Repeat for additional runs"
    )
    p.add_argument("--out", type=Path, default=Path("MoE_Lab.html"))
    args = p.parse_args()
    roots = args.root or [Path("results/gpu"), Path("results/cpu")]
    runs = [data(root) for root in roots]
    if not all("main" in run for run in runs):
        p.error("Each run needs main/summary.csv")
    template = Path(__file__).with_name("viewer.html").read_text()
    args.out.write_text(
        template.replace(
            "__RESULTS__", json.dumps(runs, ensure_ascii=False).replace("</", "<\\/")
        )
    )
