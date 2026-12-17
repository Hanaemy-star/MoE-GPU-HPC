import torch
from torch import nn

from .ffn import DenseFFN


class MoE(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Expected 1 <= top_k <= num_experts")
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList(
            DenseFFN(d_model, d_ff) for _ in range(num_experts)
        )
        self.router = nn.Linear(d_model, num_experts, bias=False)

    def load_balancing_loss(self, probs, indices):
        counts = torch.bincount(indices.flatten(), minlength=self.num_experts)
        freq = counts / indices.numel()
        return self.num_experts * (freq * probs.mean(0)).sum(), counts

    def route(self, x):
        probs = self.router(x).softmax(dim=-1)
        weights, ids = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        aux, counts = self.load_balancing_loss(probs, ids)
        return weights, ids, aux, counts

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        weights, ids, aux, counts = self.route(flat)
        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            rows, slots = torch.where(ids == i)
            if rows.numel() == 0:
                continue
            y = expert(flat[rows])
            out.index_add_(0, rows, y * weights[rows, slots, None])
        return out.reshape_as(x), aux, counts


class PackedMoE(MoE):
    """Sort assignments once. Each expert sees a contiguous slice."""

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))
        weights, ids, aux, counts = self.route(flat)
        order = ids.flatten().argsort()
        rows = order // self.top_k
        packed = flat.index_select(0, rows)
        chunks = packed.split(counts.tolist())
        values = torch.cat(
            [f(part) for f, part in zip(self.experts, chunks) if part.size(0)]
        )
        coeff = weights.flatten().index_select(0, order)
        out = torch.zeros_like(flat)
        out.index_add_(0, rows, values * coeff[:, None])
        return out.reshape_as(x), aux, counts
