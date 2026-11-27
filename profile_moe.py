import time

import torch

from torch.profiler import profile, ProfilerActivity
from src.models.moe import MoE


torch.manual_seed(42)

device = "cuda"

model = MoE(
    d_model=256,
    d_ff=1024,
    num_experts=8,
    top_k=2
).to(device)

model.eval()

x = torch.randn(
    16, 128, 256,
    device=device
)

# прогрев
with torch.inference_mode():
    for _ in range(10):
        model(x)

    torch.cuda.synchronize()

# общее время forward в MoE
start_time = time.perf_counter()

with torch.inference_mode():
    for _ in range(20):
        logits, aux, counts = model(x)

torch.cuda.synchronize()

end_time = time.perf_counter()

mean_time_ms = ((end_time - start_time) / 20) * 1000

# cuda профиль
with torch.inference_mode():

    with profile(
        activities=[
            ProfilerActivity.CPU,
            ProfilerActivity.CUDA
        ],
        record_shapes=True,
        profile_memory=True
    ) as prof:

        for _ in range(3):
            outputs, aux_loss, counts = model(x)

        torch.cuda.synchronize()

print("\n=== ONE FORWARD===")

print(f"{mean_time_ms:.4f}ms")

print("\n=== CUDA OPERATIONS ===")

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=20
    )
)
print("\n=== CPU OPERATIONS ===")

print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=20
    )
)
