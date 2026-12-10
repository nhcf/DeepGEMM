#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>

namespace deep_gemm::sched::sm80 {

template <int BLOCK_M>
CUTLASS_DEVICE int
get_compact_expert(const deep_gemm::sm80::Problem& p, const int tile, int& begin, int& end) {
    const int* tile_end = p.plan + 2 * p.experts;
    if (tile >= tile_end[p.experts - 1])
        return -1;
    int lo = 0, hi = p.experts;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (tile_end[mid] <= tile)
            lo = mid + 1;
        else
            hi = mid;
    }
    const int expert = lo;
    const int first = expert == 0 ? 0 : tile_end[expert - 1];
    begin = p.plan[expert] + (tile - first) * BLOCK_M;
    end = p.plan[p.experts + expert];
    return expert;
}

}  // namespace deep_gemm::sched::sm80

namespace deep_gemm::sm80 {

template <int BLOCK_M>
CUTLASS_GLOBAL __launch_bounds__(128, 1) void
sm80_m_grouped_int8_build_plan_impl(Problem p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int kNumThreads = 128;
    using RowScan = cub::BlockScan<int64_t, kNumThreads>;
    using TileScan = cub::BlockScan<int, kNumThreads>;
    __shared__ union {
        typename RowScan::TempStorage rows;
        typename TileScan::TempStorage tiles;
    } scratch;

    int64_t previous_rows = 0;
    int previous_tiles = 0;
    for (int first = 0; first < p.experts; first += kNumThreads) {
        const int expert = first + static_cast<int>(threadIdx.x);
        const int count = expert < p.experts ? max(0, p.metadata[expert]) : 0;
        int64_t cumulative_rows, total_rows;
        RowScan(scratch.rows).InclusiveSum(int64_t(count), cumulative_rows, total_rows);
        __syncthreads();
        const int end = int(min(previous_rows + cumulative_rows, int64_t(p.m)));
        const int begin = int(min(previous_rows + cumulative_rows - count, int64_t(p.m)));
        const int tiles = deep_gemm::sm80::ceil_div(end - begin, BLOCK_M);
        int cumulative_tiles, total_tiles;
        TileScan(scratch.tiles).InclusiveSum(tiles, cumulative_tiles, total_tiles);
        __syncthreads();
        if (expert < p.experts) {
            p.plan[expert] = begin;
            p.plan[p.experts + expert] = end;
            p.plan[2 * p.experts + expert] = previous_tiles + cumulative_tiles;
        }
        previous_rows += total_rows;
        previous_tiles += total_tiles;
    }
#endif
}

}  // namespace deep_gemm::sm80
