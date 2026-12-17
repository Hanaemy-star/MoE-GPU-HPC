from __future__ import annotations

import torch

from src.models.moe import MoE


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoE(d_model=64, d_ff=128, num_experts=4, top_k=2).to(device)
    model.eval()
    x = torch.randn(32, 64, device=device)

    with torch.inference_mode():
        output, aux_loss, counts = model(x)

    assert output.shape == x.shape, (output.shape, x.shape)
    assert torch.isfinite(output).all().item()
    assert torch.isfinite(aux_loss).item()
    assert counts.shape == (4,), counts.shape
    assert int(counts.sum().item()) == x.shape[0] * model.top_k

    print(f"Smoke test passed on {device}.")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Expert assignments: {counts.tolist()}")


if __name__ == "__main__":
    main()
