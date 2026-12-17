#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${MOE_PYTHON:-python3}"
root="runs/cpu-$(date +%Y%m%d-%H%M%S)-$$"
run() {
    "$py" -m "benchmarks.$1" "${@:2}"
}
run check_equivalence --out "$root/check.json"
run evaluate --out "$root/evaluation.json"
run bench_scaling --out "$root/main"
run plot_results "$root/main"
run bench_scaling --tokens 128 2048 --experts 8 32 --top-k 1 2 --routing random hot --out "$root/stress"
run plot_results "$root/stress"
run bench_lm --out "$root/lm"
run profile_moe --out "$root/profile"
"$py" scripts/analyze.py --root "$root"
"$py" scripts/dashboard.py --root "$root" --out "$root/MoE_Lab.html"
echo "$root"
