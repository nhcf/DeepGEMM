"""SM80 W8A8 MoE routing, reduction, and end-to-end forward helpers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _C

_MAX_SMALL_BATCH_TOKENS = 128
_DECODE_ROUTE_TILE_M = 16
_PREFILL_ALIGN = 32
_PREFILL_REDUCE_BLOCK = 1024
_GATHER_A_MIN_ROWS = 4096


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
    GatherTokens,
    Rows: tl.constexpr,
    BlockRows: tl.constexpr,
    NumExperts: tl.constexpr,
    ExpertVector: tl.constexpr,
    HasGather: tl.constexpr,
    TopK: tl.constexpr,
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
    if HasGather:
        tl.store(GatherTokens + compact_idx, route // TopK, route < Rows)


def compact_expert_routes(
    ids, num_experts, align, *, align_fn=None, return_gather=False, top_k=6
):
    """Drop block-alignment padding while preserving expert-bucket order."""
    if align_fn is None:
        raise ValueError("align_fn is required for compact_expert_routes")
    rows = ids.numel()
    routes, experts, padded = align_fn(ids, align, num_experts)
    starts = torch.empty((num_experts,), device=ids.device, dtype=torch.int32)
    counts = torch.empty_like(starts)
    inverse = torch.empty_like(ids, dtype=torch.int32)
    gather_tokens = (
        torch.empty((rows,), device=ids.device, dtype=torch.int32)
        if return_gather
        else inverse
    )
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
        gather_tokens,
        rows,
        align,
        num_experts,
        triton.next_power_of_2(num_experts),
        return_gather,
        top_k,
        num_warps=4,
    )
    if return_gather:
        return inverse, counts, gather_tokens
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


def sm80_w8a8_moe_forward(
    x,
    ids,
    weights,
    w13,
    w13_scale,
    w2,
    w2_scale,
    *,
    align_fn=None,
    use_prefill_route=None,
):
    """Execute end-to-end SM80 W8A8 INT8 routed MoE forward (top_k=6)."""
    if use_prefill_route is None:
        use_prefill_route = x.shape[0] > _MAX_SMALL_BATCH_TOKENS
    rows = ids.numel()
    num_experts = w13.shape[0]
    gemm = _C.m_grouped_gemm_int8_int8_bf16_nt_nopad
    width = w2.shape[2]
    if use_prefill_route:
        use_gather = rows > _GATHER_A_MIN_ROWS and (x.shape[1] % 128 == 0)
        if use_gather:
            inverse, counts, gather_tokens = compact_expert_routes(
                ids,
                num_experts,
                _PREFILL_ALIGN,
                align_fn=align_fn,
                return_gather=True,
                top_k=ids.shape[1] if ids.dim() > 1 else 6,
            )
            xq = x.new_empty(x.shape, dtype=torch.int8)
            scale = weights.new_empty(x.shape[0])
            _C.per_token_quant_int8(x, xq, scale)
            gate_up = x.new_empty((rows, w13.shape[1]))
            gemm(
                (xq, scale),
                (w13, w13_scale),
                gate_up,
                None,
                counts,
                gather_indices=gather_tokens,
            )
            activation = (
                xq.view(-1)[: rows * width].view(rows, width)
                if xq.numel() >= rows * width
                else x.new_empty((rows, width), dtype=torch.int8)
            )
            act_scale = weights.new_empty(rows)
            _C.silu_and_mul_quant_int8(gate_up, activation, act_scale)
            down = x.new_empty((rows, w2.shape[1]))
            gemm((activation, act_scale), (w2, w2_scale), down, None, counts)
            return reduce_expert_output(
                down,
                inverse,
                weights,
                x.new_empty(x.shape),
                block=_PREFILL_REDUCE_BLOCK,
            )
        inverse, counts = compact_expert_routes(
            ids, num_experts, _PREFILL_ALIGN, align_fn=align_fn
        )
    else:
        inverse = torch.empty_like(ids, dtype=torch.int32)
        route_slots = inverse.new_empty(rows)
        counts = inverse.new_empty(num_experts)
        _C.build_moe_route(
            ids, inverse.view(-1), route_slots, counts, _DECODE_ROUTE_TILE_M
        )

    xq = x.new_empty((rows, x.shape[1]), dtype=torch.int8)
    scale = weights.new_empty(rows)
    _C.per_token_quant_int8(x, xq, scale, inverse)
    gate_up = x.new_empty((rows, w13.shape[1]))
    gemm((xq, scale), (w13, w13_scale), gate_up, None, counts)
    activation = xq.view(-1)[: rows * width].view(rows, width)
    _C.silu_and_mul_quant_int8(gate_up, activation, scale)
    down = x.new_empty((rows, w2.shape[1]))
    gemm((activation, scale), (w2, w2_scale), down, None, counts)
    block = _PREFILL_REDUCE_BLOCK if use_prefill_route else None
    return reduce_expert_output(
        down, inverse, weights, x.new_empty(x.shape), block=block
    )
