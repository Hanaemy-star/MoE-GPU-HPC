"""Recompute published ratios and resample matched repetitions within each cell."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(folder):
    samples = read(folder / "samples.csv")
    summary = read(folder / "summary.csv")
    params = json.loads((folder / "environment.json").read_text())["args"]
    key = ("n", "e", "k", "routing") if "n" in summary[0] else ("batch", "length")

    def index(row):
        return tuple(row[k] for k in key)

    series = {}
    backends = list(dict.fromkeys(r["backend"] for r in summary))
    for row in samples:
        group = series.setdefault(index(row), {})
        reps = group.setdefault(row["backend"], {})
        assert int(row["rep"]) not in reps
        reps[int(row["rep"])] = float(row["wall_ms"])
    assert len(summary) == len(series) * len(backends)
    if key[0] == "n":
        assert len(series) == len(params["tokens"]) * len(params["experts"]) * len(
            params["top_k"]
        ) * len(params["routing"])
    else:
        assert len(series) == 4
    for row in summary:
        case = series[index(row)]
        assert set(case) == set(backends)
        reps = case[row["backend"]]
        assert set(reps) == set(range(params["repeats"]))
        med = median(reps.values())
        assert np.isclose(med, float(row["wall_ms"]), rtol=1e-10)
        assert np.isclose(
            median(case["reference"].values()) / med, float(row["speedup"]), rtol=1e-10
        )
        if "n" in row:
            assert sum(json.loads(row["counts"])) == int(row["n"]) * int(row["k"])
    return series, backends, params["repeats"]


def analyze(folder):
    series, backends, repeats = verify(folder)
    gen = np.random.default_rng(42)
    trials = 10000
    result = {}
    for name in backends[1:]:
        ratios = []
        bootstrap = []
        for case in series.values():
            ref, alt = [
                np.array([case[key][i] for i in range(repeats)])
                for key in ["reference", name]
            ]
            ratios.append(np.median(ref) / np.median(alt))
            draw = gen.integers(repeats, size=(trials, repeats))
            bootstrap.append(
                np.median(ref[draw], axis=1) / np.median(alt[draw], axis=1)
            )
        sampled = np.exp(np.log(bootstrap).mean(axis=0))
        result[name] = {
            "wins": int(np.sum(np.array(ratios) > 1)),
            "cells": len(ratios),
            "geomean": float(np.exp(np.log(ratios).mean())),
            "min": float(min(ratios)),
            "max": float(max(ratios)),
            "p025_p975": np.quantile(sampled, [0.025, 0.975]).tolist(),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/cpu"))
    args = p.parse_args()
    verify(args.root / "stress")
    out = {
        "seed": 42,
        "draws": 10000,
        "main": analyze(args.root / "main"),
        "lm": analyze(args.root / "lm"),
    }
    print(json.dumps(out, indent=2))
    (args.root / "analysis.json").write_text(json.dumps(out, indent=2) + "\n")
