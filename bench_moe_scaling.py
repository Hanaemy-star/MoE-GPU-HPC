"""Гипотеза: при фиксированном количестве токенов и Top-K увеличение числа экспертов в 
   исходной PyTorch-реализации MoE может увеличивать задержку forward вследствие
   большего количества запусков CUDA-ядер, синхронизаций и уменьшения размера отдельных GEMM."""

import time
import statistics

import torch

from src.models.moe import MoE


torch.manual_seed(42)

device = "cuda"

@torch.inference_mode()
def benchmark(num_experts: int) -> float:
    model = MoE(
                d_model=256,
                d_ff=1024,
                num_experts=num_experts,
                top_k=2
                ).to(device)

    x = torch.randn(16, 128, 256, device=device)

    model.eval()

    warm_up = 10
    for _ in range(warm_up):
        model(x)

    torch.cuda.synchronize()

    timings = []

    for _ in range(5):
        start = time.perf_counter()
        for _ in range(30):
            model(x)
        torch.cuda.synchronize()

        end = time.perf_counter()

        median_time = ((end - start) / 30) * 1000

        timings.append(median_time)

    return statistics.median(timings)

for num_experts in (4, 8, 16, 32):

    latency = benchmark(num_experts)

    print(
        f"experts={num_experts}, "
        f"latency={latency:.4f} ms"
    )
