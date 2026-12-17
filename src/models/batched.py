import torch
from torch import nn
from torch.nn import functional as F


class StackedExperts(nn.Module):
    """Frozen copy of a trained layer. Pack expert weights once at conversion."""

    def __init__(self, source):
        super().__init__()
        self.top_k = source.top_k
        self.num_experts = source.num_experts
        self.register_buffer("router", source.router.weight.detach().clone())
        for i in (1, 2):
            layers = [getattr(f, f"ffn{i}") for f in source.experts]
            self.register_buffer(
                f"w{i}", torch.stack([f.weight.detach() for f in layers])
            )
            self.register_buffer(
                f"b{i}", torch.stack([f.bias.detach() for f in layers])
            )

    def route(self, flat):
        probs = F.linear(flat, self.router).softmax(-1)
        weights, ids = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        ids = ids.flatten()
        # Fixed-size histogram avoids reading the maximum expert ID on the host.
        counts = ids.new_zeros(self.num_experts)
        counts.scatter_add_(0, ids, torch.ones_like(ids))
        aux = self.num_experts * ((counts / ids.numel()) * probs.mean(0)).sum()
        return weights, ids, aux, counts

    def forward(self, x):
        if torch.is_grad_enabled():
            raise RuntimeError("Frozen weights: use inference_mode() or no_grad()")
        flat = x.reshape(-1, x.size(-1)).contiguous()
        weights, ids, aux, counts = self.route(flat)
        out = self.compute(flat, weights, ids, counts)
        return out.reshape_as(x), aux, counts


class BatchedMoE(StackedExperts):
    """One padded batch for each linear layer. No token is dropped."""

    def compute(self, x, weights, ids, counts):
        capacity = int(counts.max())
        starts = counts.cumsum(0) - counts
        order = ids.argsort()
        rank = torch.empty_like(order)
        rank.scatter_(0, order, torch.arange(order.numel(), device=x.device))
        pos = (
            rank
            + (capacity * torch.arange(self.num_experts, device=x.device) - starts)[ids]
        )

        packed = x.new_zeros(self.num_experts * capacity, x.size(1))
        packed.index_copy_(0, pos, x.repeat_interleave(self.top_k, dim=0))
        batch = packed.view(self.num_experts, capacity, -1)
        hidden = torch.baddbmm(self.b1[:, None], batch, self.w1.transpose(1, 2))
        y = torch.baddbmm(self.b2[:, None], F.silu(hidden), self.w2.transpose(1, 2))
        selected = y.flatten(0, 1).index_select(0, pos)
        return (selected.view(x.size(0), self.top_k, -1) * weights[..., None]).sum(1)
