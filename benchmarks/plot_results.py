"""Generate plots and a Markdown table directly from a run directory."""

import argparse
import csv
import json
from pathlib import Path
from statistics import geometric_mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "reference": "#273c66",
    "packed": "#008372",
    "batched": "#d36129",
    "triton": "#754abd",
}


def report(folder):
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    env = json.loads((folder / "environment.json").read_text())["environment"]
    lines = [
        "# Измерения одного слоя MoE",
        "",
        f"{env.get('gpu', env['cpu'])} · {env['device']} · PyTorch {env['torch']} · FP32",
        "",
        "Время по таймеру хоста в мс. Коэффициент равен медиане reference, делённой на медиану варианта. Значения выше 1 означают ускорение. Дополнительная память отражает пик выделений PyTorch сверх исходного уровня серии.",
        "",
    ]
    for k, routing in sorted({(r["k"], r["routing"]) for r in rows}):
        part = [r for r in rows if (r["k"], r["routing"]) == (k, routing)]
        ns = sorted({int(r["n"]) for r in part})
        names = list(dict.fromkeys(r["backend"] for r in part))
        fig, axes = plt.subplots(
            1, len(ns), figsize=(max(6, 3.8 * len(ns)), 4.4), squeeze=False
        )
        for ax, n in zip(axes[0], ns):
            for name in names:
                series = sorted(
                    (r for r in part if int(r["n"]) == n and r["backend"] == name),
                    key=lambda r: int(r["e"]),
                )
                m = [float(r["wall_ms"]) for r in series]
                ax.errorbar(
                    [r["e"] for r in series],
                    m,
                    yerr=[
                        [v - float(r["q25"]) for r, v in zip(series, m)],
                        [float(r["q75"]) - v for r, v in zip(series, m)],
                    ],
                    fmt="o-",
                    capsize=3,
                    color=COLORS[name],
                    label=name,
                )
            ax.set_title(f"N = {n}")
            ax.set_xlabel("Число экспертов")
            ax.set_ylabel("Время, мс")
            ax.set_ylim(bottom=0)
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="y", alpha=0.22)
        fig.suptitle(
            f"{env['device'].upper()}    /    K = {k}    /    {routing}    /    медиана и квартили"
        )
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(names)
        )
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        file = f"scaling_k{k}_{routing}.png"
        fig.savefig(folder / file, dpi=160)
        plt.close(fig)
        lines.extend([f"## K = {k}, {routing}", "", f"![Время слоя]({file})", ""])
        for name in names[1:]:
            ratios = [float(r["speedup"]) for r in part if r["backend"] == name]
            lines.append(
                f"- {name} быстрее в {sum(s > 1 for s in ratios)} из {len(ratios)} точек по медиане. Геометрическое среднее отношений {geometric_mean(ratios):.3f}×."
            )
        lines.extend(
            [
                "",
                "| N | E | Вариант | мс | Q1–Q3 | коэф. | токенов/с | CUDA, мс | + МиБ | max Δ |",
                "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in part:

            def fmt(s, r=r):
                return f"{float(r[s]):.4f}" if r[s] else "—"

            lines.append(
                f"| {r['n']} | {r['e']} | {r['backend']} | {fmt('wall_ms')} | {fmt('q25')}–{fmt('q75')} | {fmt('speedup')} | {float(r['tokens_s']):.0f} | {fmt('event_ms')} | {fmt('extra_mib')} | {float(r['max_abs']):.2e} |"
            )
        lines.append("")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
