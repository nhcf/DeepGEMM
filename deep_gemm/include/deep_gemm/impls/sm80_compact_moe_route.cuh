// Single-CTA route compactor converting block-padded aligned MoE routes (`source_tile`)
// into tightly packed, zero-padding compact expert offsets (`inverse`, `route_slots`, `counts`).
#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>

namespace deep_gemm::sm80 {

// Convert padded expert-bucketed routes (`sorted_routes`, padded to `source_tile` boundaries)
// into a tightly packed, zero-padding compact schedule in a single 256-thread CTA.
//
// Algorithm:
//   1. Per source tile (`lane < padded / source_tile`), binary-search `sorted_routes`
//      in O(log source_tile) to extract exact `live` token count (valid slots < `rows`).
//   2. `Scan::ExclusiveSum(live, begin)` assigns contiguous compact row offset `row_begin[lane]`.
//   3. Accumulate `expert_count[expert]` via SMEM atomicAdd and record `expert_begin[expert]`
//      on the first tile belonging to each expert (`lane == 0 || tile_experts[lane - 1] != expert`).
//   4. Optionally emit fused plan entries (`ceil_div(count, target_tile)`) and scatter compact
//      mappings `inverse[orig_route] <-> route_slots[compact_pos]` across all `padded` slots.
template <bool kWithPlan>
CUTLASS_GLOBAL __launch_bounds__(256, 1) void
sm80_compact_moe_route_impl(const int* sorted_routes, const int* tile_experts, const int* padded_rows,
                            int* inverse, int* route_slots, int* counts, int* plan,
                            const int rows, const int experts, const int source_tile, const int target_tile) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int kNumThreads = 256;
    using Scan = cub::BlockScan<int, kNumThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int row_begin[kNumThreads];
    __shared__ int expert_count[kNumThreads];
    __shared__ int expert_begin[kNumThreads];

    const int lane = static_cast<int>(threadIdx.x);
    const int padded = *padded_rows;
    const int tiles = padded / source_tile;
    expert_count[lane] = 0;

    int expert = -1;
    int live = 0;
    if (lane < tiles) {
        expert = tile_experts[lane];
        // Padded align kernels always pack valid route IDs (`0 <= route < rows`) contiguously at
        // the front of each `source_tile`-sized block, followed by sentinel padding (`>= rows` or -1).
        // Casting to `unsigned(route) < unsigned(rows)` treats negative sentinels as > rows in one compare,
        // letting binary search find the exact live boundary in 5 steps (for `source_tile == 32`).
        int lo = 0, hi = source_tile;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (unsigned(sorted_routes[lane * source_tile + mid]) < unsigned(rows))
                lo = mid + 1;
            else
                hi = mid;
        }
        live = lo;
    }

    int begin;
    Scan(scan).ExclusiveSum(live, begin);
    __syncthreads();
    row_begin[lane] = begin;
    if (live and unsigned(expert) < unsigned(experts)) {
        atomicAdd(expert_count + expert, live);
        if (lane == 0 or tile_experts[lane - 1] != expert)
            expert_begin[expert] = begin;
    }
    __syncthreads();

    const int count = expert_count[lane];
    if (lane < experts)
        counts[lane] = count;
    if constexpr (kWithPlan) {
        const int expert_tiles = ceil_div(count, target_tile);
        int tile_begin, total;
        Scan(scan).ExclusiveSum(expert_tiles, tile_begin, total);
        if (lane == 0)
            plan[0] = total;
        if (expert_tiles) {
            const int first_row = expert_begin[lane];
            for (int tile = 0; tile < expert_tiles; ++ tile) {
                int* entry = plan + 1 + 3 * (tile_begin + tile);
                entry[0] = lane;
                entry[1] = first_row + tile * target_tile;
                entry[2] = first_row + count;
            }
        }
    }

    for (int position = lane; position < padded; position += kNumThreads) {
        const int route = sorted_routes[position];
        if (unsigned(route) < unsigned(rows)) {
            const int tile = position / source_tile;
            const int compact = row_begin[tile] + position % source_tile;
            inverse[route] = compact;
            route_slots[compact] = route;
        }
    }
#endif
}

}  // namespace deep_gemm::sm80
