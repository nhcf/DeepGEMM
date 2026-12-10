"""SM80 W8A8 MoE routing and reduction helpers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _measure_expert_ranges(
    Routes,
    Experts,
    Padded,
    Start,
    Counts,
    Rows: tl.constexpr,
    BlockRows: tl.constexpr,
    TileVector: tl.constexpr,
    Tiles: tl.constexpr,
):
    expert = tl.program_id(0)
    tile = tl.arange(0, TileVector)
    padded = tl.load(Padded)
    member = tl.load(Experts + tile, (tile < Tiles) & (tile * BlockRows < padded), -1)
    matched = member == expert
    begin = tl.min(tl.where(matched, tile, Tiles))
    end = tl.max(tl.where(matched, tile, -1))
    r = tl.arange(0, BlockRows)
    last = tl.load(Routes + end * BlockRows + r, end >= 0, Rows)
    tail = tl.sum((last < Rows).to(tl.int32))
    count = tl.maximum(end - begin, 0) * BlockRows + tail
    tl.store(Start + expert, begin)
    tl.store(Counts + expert, count)


@triton.jit
def _write_compact_inverse(
    Routes,
    Experts,
    Padded,
    Start,
    Counts,
    Inverse,
    Rows: tl.constexpr,
    BlockRows: tl.constexpr,
    NumExperts: tl.constexpr,
    ExpertVector: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile * BlockRows >= tl.load(Padded):
        return
    expert = tl.load(Experts + tile)
    local = tl.arange(0, BlockRows)
    route = tl.load(Routes + tile * BlockRows + local)
    if expert < 0:
        tl.store(Inverse + route, -1, route < Rows)
        return
    others = tl.arange(0, ExpertVector)
    count = tl.load(Counts + others, (others < NumExperts) & (others < expert), 0)
    start = tl.load(Start + expert)
    compact_start = tl.sum(count) + (tile - start) * BlockRows
    compact_idx = compact_start + local
    tl.store(Inverse + route, compact_idx, route < Rows)


def compact_expert_routes(ids, num_experts, align, *, align_fn=None):
    """Drop block-alignment padding while preserving expert-bucket order."""
    if align_fn is None:
        raise ValueError("align_fn is required for compact_expert_routes")
    rows = ids.numel()
    routes, experts, padded = align_fn(ids, align, num_experts)
    starts = torch.empty((num_experts,), device=ids.device, dtype=torch.int32)
    counts = torch.empty_like(starts)
    inverse = torch.empty_like(ids, dtype=torch.int32)
    tiles = experts.numel()
    _measure_expert_ranges[(num_experts,)](
        routes,
        experts,
        padded,
        starts,
        counts,
        rows,
        align,
        triton.next_power_of_2(tiles),
        tiles,
        num_warps=4,
    )
    _write_compact_inverse[(tiles,)](
        routes,
        experts,
        padded,
        starts,
        counts,
        inverse,
        rows,
        align,
        num_experts,
        triton.next_power_of_2(num_experts),
        num_warps=4,
    )
    return inverse, counts


@triton.jit
def _route_output(source, inverse, weights, route, cols, width: tl.constexpr):
    row = tl.load(inverse + route)
    weight = tl.load(weights + route)
    value = tl.load(source + row * width + cols, (row >= 0) & (cols < width), 0)
    return value.to(tl.float32) * weight


@triton.jit
def _reduce_expert_output(
    source, inverse, weights, output, width: tl.constexpr, block: tl.constexpr
):
    token = tl.program_id(0)
    cols = tl.program_id(1) * block + tl.arange(0, block)
    start = token * 6
    v0 = _route_output(source, inverse, weights, start, cols, width)
    v1 = _route_output(source, inverse, weights, start + 1, cols, width)
    v2 = _route_output(source, inverse, weights, start + 2, cols, width)
    v3 = _route_output(source, inverse, weights, start + 3, cols, width)
    v4 = _route_output(source, inverse, weights, start + 4, cols, width)
    v5 = _route_output(source, inverse, weights, start + 5, cols, width)
    # Match the FP32 reduction order of the validated route-major reference.
    value = (((v0 + v4) + (v1 + v5)) + v2) + v3
    tl.store(output + token * width + cols, value, cols < width)


def reduce_expert_output(source, inverse, weights, output, *, block=None):
    """Reduce compact W8A8 expert outputs (top_k=6) in exact FP32 slot order."""
    tokens, width = output.shape
    if block is None:
        block = 128 if tokens < 16 else 256
    _reduce_expert_output[(tokens, triton.cdiv(width, block))](
        source,
        inverse,
        weights,
        output,
        width,
        block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output
