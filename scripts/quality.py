"""Summarize matched training runs. Mark probe metrics separately from final CE."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build(folder):
    with (folder / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    with (folder / "curves.csv").open() as f:
        curves = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["name"] for r in summary))
    seeds = {r["seed"] for r in summary}
    for seed in seeds:
        group = [r for r in summary if r["seed"] == seed]
        assert len({r["batch_sha256"] for r in group}) == 1
        assert sorted(r["name"] for r in group) == sorted(names)
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.6))
    with (folder / "aggregate.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "parameters", "runs", "mean_ce", "sd_ce"])
        for i, name in enumerate(names):
            color = ["#334A72", "#326FC6", "#B04924", "#008374"][i]
            rows = [r for r in summary if r["name"] == name]
            values = [float(r["ce"]) for r in rows]
            writer.writerow(
                [
                    name,
                    rows[0]["parameters"],
                    len(values),
                    mean(values),
                    stdev(values) if len(values) > 1 else None,
                ]
            )
            groups = defaultdict(list)
            for r in curves:
                if r["name"] == name:
                    groups[int(r["step"])].append(float(r["probe_ce"]))
            steps = sorted(groups)
            ax[0].plot(
                steps,
                [mean(groups[s]) for s in steps],
                label=name,
                color=color,
                marker="o",
                ms=4,
            )
            ax[1].scatter([i] * len(values), values, s=32, color=color, alpha=0.72)
            ax[1].hlines(mean(values), i - 0.25, i + 0.25, colors=color, lw=3)
    ax[0].set_title("Средняя CE на 8 192 байтах")
    ax[0].set_xlabel("Шаг обучения")
    ax[0].legend(frameon=False)
    ax[1].set_title("Итоговая CE на 111 488 байтах")
    ax[1].set_xticks(range(len(names)), names)
    ax[1].set_xlabel("Точки — запуски, черта — среднее")
    for a in ax:
        a.grid(axis="y", alpha=0.22)
        a.set_ylabel("Нат на байт")
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "quality.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    build(p.parse_args().folder)
