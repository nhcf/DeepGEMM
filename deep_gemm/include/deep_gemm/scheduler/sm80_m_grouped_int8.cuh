// Compact expert tile schedulers for SM80 INT8 grouped GEMMs:
// - Offline `sm80_m_grouped_int8_build_plan_impl` + binary search (`get_compact_expert`)
// - CTA-local `get_inline_compact_expert` (InlinePlan, ~1 KiB SMEM) saving the plan kernel launch
#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>

namespace deep_gemm::sched::sm80 {

// Map a linear compact M-tile index to `(expert, begin, end)` by binary-searching the
// precomputed `[3, E]` plan (`plan[0..E)` = row begin, `[E..2E)` = row end, `[2E..3E)` = cumulative tiles).
template <int BLOCK_M>
CUTLASS_DEVICE int
// Resolve which expert and compact row slice `[begin, end)` own linear M-tile index `tile`.
//
// Layout of precomputed `p.plan` (`int32[3 * E]`):
//   plan[0 .. E-1]   = expert_begin[e] : inclusive start row in compacted A / Y buffers
//   plan[E .. 2E-1]  = expert_end[e]   : exclusive end row in compacted A / Y buffers
//   plan[2E .. 3E-1] = tile_end[e]     : inclusive prefix sum of `ceil((end - begin) / BLOCK_M)`
//
// Why compact + zero-padded:
//   Each active expert starts right at `expert_end[e - 1]` with zero inter-expert padding.
//   Empty experts (`begin == end`) contribute 0 tiles (`tile_end[e] == tile_end[e - 1]`).
//   Lower-bound binary search finds the smallest `e` with `tile < tile_end[e]` in O(log E)
//   (<= 8 iterations for E=256), returning `begin` offset by `(tile - first_tile) * BLOCK_M`.
//   If `tile >= tile_end[E - 1]`, no work remains and `-1` triggers an immediate CTA exit.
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

// Compute the compact expert tile mapping directly inside the GEMM CTA using two warp-scan
// CUB BlockScans over `p.metadata[0..E)` (~1 KiB SMEM), eliminating the `build_plan` launch.
// Requires `p.experts <= 256` and `kNumThreads <= 256` dividing 256 evenly.
template <int kNumThreads, int BLOCK_M>
CUTLASS_DEVICE int
// InlinePlan scheduler: compute `(expert, begin, end)` inside every GEMM CTA in ~0.2 us,
// eliminating the standalone `build_plan` kernel launch and global sync on small Decode batches.
//
// SMEM & thread mapping (`kMaxExperts = 256`, `kItems = 256 / kNumThreads`):
//   Thread `t` owns contiguous expert slice `[t * kItems, (t + 1) * kItems)` using CUB
//   `BLOCK_SCAN_WARP_SCANS` (only ~1 KiB SMEM + one `int match[3]` broadcast slot).
//
// Two-pass CTA-local algorithm:
//   1. Read `p.metadata[expert]` (= per-expert row counts `counts[i]`), clamped to `[0, p.m]`.
//   2. Pass 1 (`Scan::InclusiveSum(counts, rows)`): compute exact unpadded `[starts[i], stops[i])`
//      row spans and convert each span to `tile_counts[i] = ceil_div(stops[i] - starts[i], BLOCK_M)`.
//   3. `__syncthreads()` separates scratch reuse between Pass 1 and Pass 2.
//   4. Pass 2 (`Scan::InclusiveSum(tile_counts, tile_ends)`): compute cumulative tile bounds.
//      The unique thread where `tile in [tile_ends[i] - tile_counts[i], tile_ends[i])` writes
//      `(expert, starts[i] + (tile - first) * BLOCK_M, stops[i])` into `__shared__ match[3]`.
//   5. Final `__syncthreads()` broadcasts `match[0..2]` to every thread in the CTA.
//
// Constraint: requires `p.experts <= 256` and `kNumThreads` dividing 256 (verified by heuristics).
get_inline_compact_expert(const deep_gemm::sm80::Problem& p, const int tile, int& begin, int& end) {
    constexpr int kMaxExperts = 256;
    constexpr int kItems = kMaxExperts / kNumThreads;
    using Scan = cub::BlockScan<int, kNumThreads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ int match[3];
    if (threadIdx.x == 0)
        match[0] = -1;

    int counts[kItems], rows[kItems], starts[kItems], stops[kItems], tile_counts[kItems], tile_ends[kItems];
    #pragma unroll
    for (int i = 0; i < kItems; ++ i) {
        const int expert = static_cast<int>(threadIdx.x) * kItems + i;
        counts[i] = expert < p.experts ? min(p.m, max(0, p.metadata[expert])) : 0;
    }
    Scan(scratch).InclusiveSum(counts, rows);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < kItems; ++ i) {
        starts[i] = min(rows[i] - counts[i], p.m);
        stops[i] = min(rows[i], p.m);
        tile_counts[i] = deep_gemm::sm80::ceil_div(stops[i] - starts[i], BLOCK_M);
    }
    Scan(scratch).InclusiveSum(tile_counts, tile_ends);
    #pragma unroll
    for (int i = 0; i < kItems; ++ i) {
        const int first = tile_ends[i] - tile_counts[i];
        if (tile >= first and tile < tile_ends[i]) {
            match[0] = static_cast<int>(threadIdx.x) * kItems + i;
            match[1] = starts[i] + (tile - first) * BLOCK_M;
            match[2] = stops[i];
        }
    }
    __syncthreads();
    if (match[0] >= 0) {
        begin = match[1];
        end = match[2];
    }
    return match[0];
}

}  // namespace deep_gemm::sched::sm80

namespace deep_gemm::sm80 {

// Single-CTA prefix-sum kernel populating `p.plan[3, E]` for large-expert or non-inline runs.
template <int BLOCK_M>
CUTLASS_GLOBAL __launch_bounds__(128, 1) void
// Standalone single-CTA prefix-sum kernel populating `p.plan[3, E]` when `E > 256` or when
// inline scanning would duplicate work across large Prefill grids.
//
// Chunks experts in strips of `kNumThreads = 128`, threading two running totals across
// chunks (`previous_rows` in `int64_t` to avoid overflow, `previous_tiles` in `int32`):
//   1. Pass A (`RowScan::InclusiveSum`): sums clamped `metadata[e]` counts to emit compact
//      unpadded `[begin, end)` boundaries into `plan[0..E)` and `plan[E..2E)`.
//   2. Pass B (`TileScan::InclusiveSum`): sums `ceil_div(end - begin, BLOCK_M)` per chunk
//      (after `__syncthreads()` freeing `scratch.rows`) and writes `plan[2E..3E)`.
// Notice `previous_rows` and `previous_tiles` accumulate `total_rows` / `total_tiles`
// returned by CUB across chunks so `E` is unbounded.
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
