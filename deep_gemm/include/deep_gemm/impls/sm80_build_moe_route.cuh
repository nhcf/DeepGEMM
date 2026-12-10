#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cstdint>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>

namespace deep_gemm::sm80 {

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
            const unsigned int peers = __match_any_sync(active, int(expert));
            const int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == unsigned(leader))
                base = atomicAdd(shared_counts + expert, __popc(peers));
            ranks[part] = __shfl_sync(peers, base, leader) + __popc(peers & ((1u << lane) - 1));
        }
    }
    __syncthreads();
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
