#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset TRITON_INTERPRET
if [[ -n "${MOE_PYTHON:-}" ]]; then
    py=("$MOE_PYTHON")
elif command -v uv >/dev/null; then
    py=(uv run --frozen python)
else
    py=(python3)
fi
"${py[@]}" - <<'PY'
import torch
print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. No GPU measurements made. See docs/GPU.md")
import triton
print(torch.cuda.get_device_name(), "Triton", triton.__version__)
PY
root="runs/cuda-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$root"
echo "Directory: $root"
run() {
    "${py[@]}" -m "benchmarks.$1" "${@:2}"
}
run check_equivalence --device cuda --backends packed batched triton --out "$root/check.json"
run bench_scaling --device cuda --warmup 10 --repeats 7 --iterations 20 --out "$root/main"
run plot_results "$root/main"
run bench_scaling --device cuda --tokens 128 2048 --experts 8 32 --top-k 1 2 \
    --routing random hot --out "$root/stress"
run plot_results "$root/stress"
run bench_lm --device cuda --out "$root/lm"
run profile_moe --device cuda --out "$root/profile"
run evaluate --device cuda --out "$root/evaluation.json"
"${py[@]}" scripts/analyze.py --root "$root"
"${py[@]}" scripts/dashboard.py --root "$root" --out "$root/MoE_Lab.html"
"${py[@]}" -c 'import shutil,sys; folder=sys.argv[1]; print(shutil.make_archive(folder,"zip",folder))' "$root"
