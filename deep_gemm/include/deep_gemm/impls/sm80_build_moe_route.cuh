// Single-CTA small-batch MoE route builder for Decode (`rows <= 1024, experts <= 256`).
// Replaces multi-kernel `moe_align_block_size` + Triton compaction with one warp-aggregated kernel.
#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cstdint>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>

namespace deep_gemm::sm80 {

// Build zero-padding compact expert offsets, bidirectional route maps, and optional tile plan
// in a single 256-thread CTA for Decode batches (`rows <= 1024, experts <= 256`).
//
// End-to-end 3-phase flow:
//   Phase 1 (Histogram + intra-expert rank assignment, strided 4 rows/thread):
//     Instead of every lane contending via raw atomicAdd on `shared_counts[expert]`,
//     use warp-level match-any aggregation (see inline comment below) to collapse
//     all warp peers targeting the same expert into ONE shared atomicAdd.
//   Phase 2 (ExclusiveSum -> compact expert row starts & optional tile plan):
//     `Scan::ExclusiveSum(count, begin)` yields exact unpadded expert offsets `row_starts[e]`.
//     When `kWithPlan`, a second ExclusiveSum computes `[expert_id, block_begin, expert_end]`
//     triples into `plan[1 + 3*tile ..]` and total tile count into `plan[0]`.
//   Phase 3 (Bidirectional permutation writeback):
//     `compact_row = row_starts[expert] + ranks[part]`
//     - `inverse[orig_route] = compact_row`      (scatter target used by per_token_quant)
//     - `route_slots[compact_row] = orig_route`  (gather source for routed output / reduce)
template <class index_t, bool kWithPlan>
CUTLASS_GLOBAL __launch_bounds__(256, 1) void
sm80_build_moe_route_impl(const index_t* ids, int* inverse, int* route_slots,
                          int* counts, int* plan, const int rows, const int experts, const int tile_m) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int kNumThreads = 256;
    constexpr int kRowsPerThread = 4;
    using Scan = cub::BlockScan<int, kNumThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int shared_counts[kNumThreads];
    __shared__ int row_starts[kNumThreads];

    const int thread = static_cast<int>(threadIdx.x);
    const unsigned int lane = static_cast<unsigned int>(thread) & 31u;
    shared_counts[thread] = 0;
    __syncthreads();

    int expert_ids[kRowsPerThread];
    int ranks[kRowsPerThread];
    #pragma unroll
    for (int part = 0; part < kRowsPerThread; ++ part) {
        const int row = thread + part * kNumThreads;
        const auto expert = row < rows ? ids[row] : index_t(-1);
        const bool valid = uint64_t(expert) < uint64_t(experts);
        const auto active = __ballot_sync(0xffffffff, valid);
        expert_ids[part] = valid ? int(expert) : -1;
        if (valid) {
            // Warp-match aggregation formula:
            //   - `active`: bitmask of lanes in the warp holding valid expert IDs `[0, experts)`.
            //   - `peers = __match_any_sync(active, int(expert))`: bitmask of all lanes in this
            //     warp routing to the exact same `expert`.
            //   - `leader = __ffs(peers) - 1`: lowest lane index inside `peers` issues the sole
            //     `atomicAdd(shared_counts + expert, __popc(peers))`, returning `base` for the group.
            //   - `__shfl_sync(peers, base, leader)` broadcasts `base` to all matching peers.
            //   - `__popc(peers & ((1u << lane) - 1))` counts matching peers strictly below `lane`,
            //     yielding each lane's deterministic, collision-free intra-expert rank.
            const unsigned int peers = __match_any_sync(active, int(expert));
            const int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == unsigned(leader))
                base = atomicAdd(shared_counts + expert, __popc(peers));
            ranks[part] = __shfl_sync(peers, base, leader) + __popc(peers & ((1u << lane) - 1));
        }
    }
    __syncthreads();

    // Compute contiguous compact expert starts via BlockScan exclusive prefix sum.
    const int count = shared_counts[thread];
    int begin;
    Scan(scan).ExclusiveSum(count, begin);
    __syncthreads();
    row_starts[thread] = begin;
    if (thread < experts)
        counts[thread] = count;
    if constexpr (kWithPlan) {
        const int tile_count = ceil_div(count, tile_m);
        int tile_begin, total;
        Scan(scan).ExclusiveSum(tile_count, tile_begin, total);
        if (thread == 0)
            plan[0] = total;
        for (int tile = 0; tile < tile_count; ++ tile) {
            int* entry = plan + 1 + 3 * (tile_begin + tile);
            entry[0] = thread;
            entry[1] = begin + tile * tile_m;
            entry[2] = begin + count;
        }
    }
    __syncthreads();

    // Scatter bidirectional route indices (`inverse[orig] <-> route_slots[compact]`).
    #pragma unroll
    for (int part = 0; part < kRowsPerThread; ++ part) {
        const int row = thread + part * kNumThreads;
        if (row < rows) {
            const int expert = expert_ids[part];
            if (expert >= 0) {
                const int compact_row = row_starts[expert] + ranks[part];
                inverse[row] = compact_row;
                route_slots[compact_row] = row;
            } else {
                inverse[row] = -1;
            }
        }
    }
#endif
}

}  // namespace deep_gemm::sm80
