"""SM80 W8A8 MoE routing, reduction, and end-to-end forward helpers."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _C

# Routing & kernel dispatch thresholds calibrated on SM80:
#   _MAX_SMALL_BATCH_TOKENS = 128 : Decode regime using single-CTA C++ `build_moe_route` +
#                                   InlinePlan + fused scatter quantization (`quant + topk`).
#   _DECODE_ROUTE_TILE_M    = 16  : Decode plan tile size matching compact narrow GEMMs.
#   _PREFILL_ALIGN          = 32  : Triton bucket alignment before C++ `compact_moe_route` compaction.
#   _PREFILL_REDUCE_BLOCK   = 1024: Block size along hidden dimension `H` for Prefill weighted reduce.
#   _GATHER_A_MIN_ROWS      = 4096: Above 4096 routed tokens (at 128B-aligned H), GatherA avoids writing
#                                   `top_k` (=6x) replicated INT8 activation copies (~210 MB saved), keeping
#                                   `xq` contiguous so `per_token_quant` saturates HBM and weights/xq stay in L2.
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
    """Find first aligned tile (`Start`) and exact non-padded row count (`Counts`) per expert."""
    expert = tl.program_id(0)
    tile = tl.arange(0, TileVector)
    padded = tl.load(Padded)
    member = tl.load(Experts + tile, (tile < Tiles) & (tile * BlockRows < padded), -1)
    matched = member == expert
    begin = tl.min(tl.where(matched, tile, Tiles))
    end = tl.max(tl.where(matched, tile, -1))
    # Only the last aligned block of an expert can contain `< BlockRows` valid route entries.
    r = tl.arange(0, BlockRows)
    last = tl.load(Routes + end * BlockRows + r, end >= 0, Rows)
    tail = tl.sum((last < Rows).to(tl.int32))
    count = tl.maximum(end - begin, 0) * BlockRows + tail
    tl.store(Start + expert, begin)
    tl.store(Counts + expert, count)


@triton.jit
# Scatter compact bidirectional route indices in Triton (`_write_compact_inverse`):
#   - `Inverse[route] = compact_idx` maps `(token * top_k + k) -> compacted GEMM row`
#     for small-batch scatter quant or output gather.
#   - When `HAS_GATHER_TOKENS`, writes `GatherTokens[compact_idx] = route // TopK` (`int32`, only ~196 KB)
#     for virtually zero overhead (+0.2 us), enabling GatherA prefill GEMMs to read from the
#     unreplicated `[B, H]` quantized activation matrix directly via `route_slots[a_row]`.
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
    """Write route->compact `Inverse` map and optional compact->token `GatherTokens` table."""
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
        # `route // TopK` maps each compact row directly back to its source token in `x` / `xq`.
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
    """Load one routed expert output row and scale by its routing weight in FP32."""
    row = tl.load(inverse + route)
    weight = tl.load(weights + route)
    value = tl.load(source + row * width + cols, (row >= 0) & (cols < width), 0)
    return value.to(tl.float32) * weight


@triton.jit
# Fixed-topology FP32 accumulation tree across `top_k == 6` expert outputs (`enable_fp_fusion=False`).
# Pairwise reduction `(((v0 + v4) + (v1 + v5)) + v2) + v3` with FP contraction disabled guarantees
# exact IEEE addition order across Triton/PTX codegen so MoE output parity is deterministic down to 0 ULP.
def _reduce_expert_output(
    source, inverse, weights, output, width: tl.constexpr, block: tl.constexpr
):
    """Deterministic Top-6 FP32 reduction matching reference summation tree order."""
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


# End-to-end SM80 W8A8 MoE forward orchestrator (Decode vs Prefill dual-path pipeline):
#   1. Routing & compaction: `build_moe_route` (single-CTA for tokens <= 128) or Triton align
#      + `compact_moe_route` (Prefill), producing zero-padding expert counts & bidirectional maps.
#   2. Quantize & GEMM1 (`gate_up`):
#      - GatherA path (`rows > 4096 and H % 128 == 0`): quantizes `[B, H]` sequentially once;
#        GEMM1 gathers activations via `route_slots = gather_tokens` outside its K-loop.
#      - Scatter path: fuses per-token INT8 quant + `top_k` scatter directly into `xq[M, H]`.
#   3. Fused SiLU*Up + Quant (`silu_and_mul_quant_int8`): reads GEMM1 `[M, 2*I]` BF16, applies
#      bit-exact register BF16 rounding boundary, and aliases quantized `[M, I]` INT8 output
#      in-place onto the `xq` buffer when `I <= H`, minimizing peak activation memory.
#   4. GEMM2 (`down`) + weighted reduce (`reduce_expert_output`): decodes use optional fused
#      `routed_out` scatter to cut global round-trips; prefills use blocked FP32 reduction.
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
            # Large Prefill GatherA path: quantize `x` once into `[B, K]` (saving 6x memory/writes)
            # and let the Prefill GEMM gather `xq`/`scale` rows via `gather_tokens`.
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
            # Reuse `xq` storage in-place for post-SiLU INT8 activations when `H >= 6*I` (typical).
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
        # Small-batch Decode path: build compact route tables in one CTA without Triton alignment overhead.
        inverse = torch.empty_like(ids, dtype=torch.int32)
        route_slots = inverse.new_empty(rows)
        counts = inverse.new_empty(num_experts)
        _C.build_moe_route(
            ids, inverse.view(-1), route_slots, counts, _DECODE_ROUTE_TILE_M
        )

    # Scatter-quantize directly into compact order, reuse `xq` in-place for SiLU+Quant, then down + reduce.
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
