"""Recompute the GPU study from series means. Does not require CUDA."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median, quantiles

if __package__:
    from .analyze import analyze, verify
else:
    from analyze import analyze, verify


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(int(row[x]) for x in ("n", "e", "k")) + (row["routing"],)


def audit(folder, env):
    config = read(folder / "environment.json")
    assert config["environment"] | {"date_utc": None} == env | {"date_utc": None}
    settings = config["args"]
    original = records(folder / "samples.csv")
    summary = records(folder / "summary.csv")
    verify(folder)
    names = settings["backends"]
    groups = defaultdict(list)
    positions = defaultdict(set)
    expected = set(
        product(
            settings["tokens"],
            settings["experts"],
            settings["top_k"],
            settings["routing"],
        )
    )
    assert len(summary) == len(expected) * len(names)
    assert len(original) == len(summary) * settings["repeats"]
    for row in original + summary:
        assert row["device"] == "cuda" and row["dtype"] == "fp32"
        assert (
            int(row["d"]) == settings["d_model"] and int(row["h"]) == settings["d_ff"]
        )
        assert int(row["seed"]) == settings["seed"]
        assert key(row) in expected and row["backend"] in names
    for row in original:
        ident = key(row)
        assert int(row["iterations"]) == settings["iterations"]
        assert all(
            isfinite(float(row[k])) and float(row[k]) > 0
            for k in ("wall_ms", "event_ms", "extra_mib")
        )
        positions[ident, row["rep"]].add(int(row["position"]))
        groups[ident, row["backend"]].append(row)
    assert all(v == set(range(len(names))) for v in positions.values())
    cells = defaultdict(dict)
    for row in summary:
        n, e, k, r = ident = key(row)
        name = row["backend"]
        assert name not in cells[ident]
        samples = groups[ident, name]
        q1, t, q3 = quantiles(
            [float(v["wall_ms"]) for v in samples], n=4, method="inclusive"
        )
        event = median(float(v["event_ms"]) for v in samples)
        peak = max(float(v["extra_mib"]) for v in samples)
        counts = json.loads(row["counts"])
        assert len(counts) == e and sum(counts) == n * k
        assert min(counts) >= 0 and max(counts) <= n
        if r == "hot":
            assert counts == [n] * k + [0] * (e - k)
        for col, val in [
            ("wall_ms", t),
            ("event_ms", event),
            ("extra_mib", peak),
            ("q25", q1),
            ("q75", q3),
            ("tokens_s", 1000 * n / t),
            ("load_ratio", max(counts) * e / (n * k)),
        ]:
            assert isclose(val, float(row[col]), rel_tol=1e-10), (ident, name, col)
        cells[ident][name] = row
    assert all(
        len({v["counts"] for v in cell.values()}) == 1 for cell in cells.values()
    )
    assert all(set(cell) == set(names) for cell in cells.values())

    def winner(cell):
        return min(cell, key=lambda b: float(cell[b]["wall_ms"]))

    def ratio(cell, name, field):
        return float(cell["reference"][field]) / float(cell[name][field])

    stats = analyze(folder)
    for name in names[1:]:
        stats[name]["first_place"] = sum(winner(c) == name for c in cells.values())
        stats[name]["event_geomean"] = geometric_mean(
            ratio(c, name, "event_ms") for c in cells.values()
        )
        stats[name]["max_abs"] = max(float(c[name]["max_abs"]) for c in cells.values())
    result = {
        "series": len(original),
        "timed_forwards": len(original) * settings["iterations"],
        "cells": len(cells),
        "backends": stats,
        "first_by_n": {
            str(n): dict(
                Counter(winner(c) for ident, c in cells.items() if ident[0] == n)
            )
            for n in settings["tokens"]
        },
    }
    return result, cells


def main(root):
    checks = read(root / "check.json")
    env = checks["environment"]
    assert not checks["interpreter"] and env["device"] == "cuda"
    main_results, main_grid = audit(root / "main", env)
    stress_results, stress_grid = audit(root / "stress", env)
    profile = read(root / "profile/operators.json")
    steps = profile["args"]["steps"]
    operations = [
        "aten::nonzero",
        "aten::index_add_",
        "aten::addmm",
        "aten::baddbmm",
        "cudaStreamSynchronize",
        "cudaLaunchKernel",
        "cudaLaunchKernelExC",
        "cuLaunchKernelEx",
        "_project",
        "_combine",
    ]
    per_forward = {
        name: {op: v.get(op, {}).get("calls", 0) / steps for op in operations}
        for name, v in profile["results"].items()
    }
    report = {
        "gpu": env["gpu"],
        "n_checks": len(checks["cases"]),
        "max_abs_checks": max(v["max_abs"] for v in checks["cases"]),
        "main": main_results,
        "stress": stress_results,
        "profile": profile["args"],
        "calls_per_forward": per_forward,
        "bootstrap": {"draws": 10000, "seed": 42},
    }
    repeat = []
    for ident in sorted(main_grid.keys() & stress_grid.keys()):
        left, right = main_grid[ident], stress_grid[ident]
        for name in left:
            assert left[name]["counts"] == right[name]["counts"]
            t, t2 = float(left[name]["wall_ms"]), float(right[name]["wall_ms"])
            repeat.append(
                {
                    "n": ident[0],
                    "e": ident[1],
                    "k": ident[2],
                    "backend": name,
                    "main_ms": t,
                    "stress_ms": t2,
                    "change_pct": 100 * (t2 / t - 1),
                    "main_speedup": float(left[name]["speedup"]),
                    "stress_speedup": float(right[name]["speedup"]),
                }
            )
    if repeat:
        with (root / "repeat.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(repeat[0]))
            writer.writeheader()
            writer.writerows(repeat)
    (root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/gpu"))
    main(p.parse_args().root)
