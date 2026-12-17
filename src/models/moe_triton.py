"""FP32 inference. The two projections fuse dispatch and scatter, respectively."""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from .batched import StackedExperts


@triton.jit
def _project(
    X,
    W,
    B,
    Order,
    Starts,
    Tiles,
    Out,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    DIN: tl.constexpr,
    DOUT: tl.constexpr,
    FIRST: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    experts = tl.arange(0, E_PAD)
    ends = tl.load(Tiles + experts + 1, mask=experts < E, other=2147483647)
    expert = tl.sum((tile >= ends).to(tl.int32), axis=0)
    if expert >= E:
        return
    start = tl.load(Starts + expert)
    stop = tl.load(Starts + expert + 1)
    first_tile = tl.load(Tiles + expert)
    rows = start + (tile - first_tile) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    slot = tl.load(Order + rows, mask=rows < stop, other=0).to(tl.int32)
    if FIRST:
        src = slot // K
        dst = rows
    else:
        src = rows
        dst = slot

    acc = tl.full((BM, BN), 0.0, tl.float32)
    for step in range(tl.cdiv(DIN, BK)):
        inner = step * BK + tl.arange(0, BK)
        a = tl.load(
            X + src[:, None] * DIN + inner[None, :],
            mask=(rows[:, None] < stop) & (inner[None, :] < DIN),
            other=0.0,
        )
        b = tl.load(
            W + (expert * DOUT + cols[None, :]) * DIN + inner[:, None],
            mask=(inner[:, None] < DIN) & (cols[None, :] < DOUT),
            other=0.0,
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    bias = tl.load(B + expert * DOUT + cols, mask=cols < DOUT, other=0.0)
    acc = acc + bias[None, :]
    if FIRST:
        acc = acc * tl.sigmoid(acc)
    tl.store(
        Out + dst[:, None] * DOUT + cols[None, :],
        acc,
        mask=(rows[:, None] < stop) & (cols[None, :] < DOUT),
    )


@triton.jit
def _combine(
    Slots, Weights, Out, K: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(K):
        pos = token * K + j
        weight = tl.load(Weights + pos)
        y = tl.load(Slots + pos * D + col, mask=col < D, other=0.0)
        result += weight * y
    tl.store(Out + token * D + col, result, mask=col < D)


def prefix(counts):
    return torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))


class TritonMoE(StackedExperts):
    def compute(self, x, weights, ids, counts):
        if not x.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
            raise RuntimeError("TritonMoE needs CUDA or TRITON_INTERPRET=1 for tests")
        if x.dtype != torch.float32 or weights.dtype != torch.float32:
            raise TypeError("TritonMoE supports FP32 only")
        n, d = x.shape
        e, h, _ = self.w1.shape
        k = self.top_k
        m = n * k
        bm, bn, bk = 32, 64, 32
        order = ids.argsort().int()
        sizes = counts.int()
        starts = prefix(sizes)
        tiles = prefix((sizes + bm - 1) // bm)
        # Rounding up each segment adds at most E-1 tiles beyond ceil(m/bm).
        max_tiles = triton.cdiv(m, bm) + e - 1
        hidden = x.new_empty(m, h)
        slots = x.new_empty(m, d)
        out = torch.empty_like(x)
        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            for src, w, b, dst, first in (
                (x, self.w1, self.b1, hidden, True),
                (hidden, self.w2, self.b2, slots, False),
            ):
                grid = (max_tiles, triton.cdiv(w.size(1), bn))
                _project[grid](
                    src,
                    w,
                    b,
                    order,
                    starts,
                    tiles,
                    dst,
                    e,
                    triton.next_power_of_2(e),
                    k,
                    w.size(2),
                    w.size(1),
                    first,
                    bm,
                    bn,
                    bk,
                    num_warps=4,
                    num_stages=2,
                )
            _combine[(n, triton.cdiv(d, 256))](
                slots, weights.contiguous(), out, k, d, 256
            )
        return out
