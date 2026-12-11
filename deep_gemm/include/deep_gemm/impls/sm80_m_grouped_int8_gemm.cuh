// SM80 W8A8-INT8 grouped GEMM microkernel family:
// 1. `ShortKNarrow`: single-barrier kernel for small-M, short-K (K <= 256) decode down-proj (`BlockM in {8, 16}`).
// 2. `ShortK`: 64x128 8-warp short-K kernel with swizzled BF16 SMEM epilogue for vectorized 128-bit stores.
// 3. `Prefill`: 8-warp dynamic-SMEM (>48 KiB) kernel with register fragment ping-pong double buffering,
//    short-K overlapped drain, `st.global.cs` epilogue, 2D L2 CTA swizzle (kGroupM=8), and GatherA.
// 4. `Grouped`: general 3-stage `cp.async` or direct-load kernel supporting Compact, Labeled, Contiguous,
//    and Masked layouts with optional InlinePlan and fused weighted routed epilogue.
#pragma once

#include <cuda_runtime.h>

#include <cute/arch/copy_sm80.hpp>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/common/sm80_grouped_int8.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm80.cuh>
#include <deep_gemm/ptx/sm80.cuh>
#include <deep_gemm/scheduler/sm80_m_grouped_int8.cuh>

namespace deep_gemm::sm80 {

// Direct global 32-bit fragment loader used by the un-staged (`BLOCK_K == 0`) fallback path.
template <bool kIsAligned>
CUTLASS_DEVICE uint32_t
load_fragment(const int8_t* row, const int col, const int k, const bool valid_row) {
    if (not valid_row)
        return 0;
    if constexpr (kIsAligned)
        return *reinterpret_cast<const uint32_t*>(row + col);
    uint32_t value = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++ b)
        if (col + b < k)
            value |= uint32_t(static_cast<uint8_t>(row[col + b])) << (8 * b);
    return value;
}

// Cooperatively async-copy one `(BLOCK_N + BLOCK_M) x BLOCK_K` stage of weights (B) and
// activations (A) into swizzled shared memory using predicated 16B `cp.async` zero-fill.
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int kNumThreads>
CUTLASS_DEVICE void
copy_stage(int8_t* stage, const Problem& p, const int expert,
           const int begin, const int end, const int first_col, const int k_begin) {
    constexpr int kStrips = BLOCK_K / 16;
    constexpr int kPieces = (BLOCK_N + BLOCK_M) * kStrips;
    for (int part = static_cast<int>(threadIdx.x); part < kPieces; part += kNumThreads) {
        const int row = part / kStrips;
        const int col = (part % kStrips) * 16;
        const int k = k_begin + col;
        if (row < BLOCK_N) {
            const int out_col = first_col + row;
            const bool valid = k < p.k and out_col < p.n;
            const int8_t* src = valid ? p.b + (int64_t(expert) * p.n + out_col) * p.k + k : p.b;
            ptx::cp_async_zfill_16(stage + mma::sm80::get_swizzled_smem_offset<BLOCK_K>(row, col), src, valid);
        } else {
            const int a_row = begin + (row - BLOCK_N);
            const bool valid = k < p.k and a_row < end;
            const int8_t* src = valid ? p.a + int64_t(a_row) * p.k + k : p.a;
            ptx::cp_async_zfill_16(stage + mma::sm80::get_swizzled_smem_offset<BLOCK_K>(row, col), src, valid);
        }
    }
    cute::cp_async_fence();
}

// Kernel 1: Generalized narrow short-K microkernel (`BlockM in {8, 16}`, `BlockN in {64, 128}`,
// `kNumStages in 1..4`, `BLOCK_K = 64`). Issues all K stages upfront and synchronizes once,
// cutting barrier overhead on decode down projections (`K <= 256`).
template <int BLOCK_M, int BLOCK_N, int kNumStages, bool kWithInlinePlan, bool kIsRouted>
CUTLASS_GLOBAL __launch_bounds__((BLOCK_N / 16) * 32) void
// Kernel 1: `ShortKNarrow` specialized Decode/small-batch GEMM (`K <= kNumStages * 64`, `BLOCK_K = 64`).
//
// Core optimizations over the general grouped GEMM:
//   1. Single-wait / single-barrier K pipeline:
//      Because `K <= 192` or `<= 256` fits completely in static SMEM (`kNumStages` tiles x 64B),
//      all `k_tiles` are prefetched up front via `cp.async.cg`, retired with ONE `cp_async_wait<0>()`
//      and ONE `__syncthreads()`, then computed sequentially across stages.
//   2. Swapped-operand MMA (`W @ A.T`) without epilogue SMEM staging:
//      Each warp computes a `BLOCK_M x 16` output strip (`acc[BLOCK_M / 8][4]`).
//      Because m16n8k32 maps weight rows (16) across groups (group, group+8) and token rows (8)
//      across thread-in-group (lane & 3) * 2 + (elt & 1), threads already own disjoint output
//      scalars and dequantize directly in registers without needing SMEM epilogue swizzling.
//   3. Optional InlinePlan (`kWithInlinePlan`) and fused weighted scatter (`kIsRouted`).
sm80_m_grouped_int8_short_k_narrow_gemm_impl(Problem p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    DG_STATIC_ASSERT(BLOCK_M == 8 or BLOCK_M == 16, "short_k_narrow_gemm supports BLOCK_M 8 or 16");
    DG_STATIC_ASSERT(BLOCK_N == 64 or BLOCK_N == 128, "short_k_narrow_gemm supports BLOCK_N 64 or 128");
    DG_STATIC_ASSERT(kNumStages >= 1 and kNumStages <= 4, "short_k_narrow_gemm supports 1..4 stages");
    constexpr int BLOCK_K = 64;
    constexpr int kNumWarps = BLOCK_N / 16;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kStageSize = (BLOCK_M + BLOCK_N) * BLOCK_K;
    DG_STATIC_ASSERT(kNumStages * kStageSize <= 48 * 1024, "Static shared memory must fit in 48 KiB");
    __shared__ alignas(16) int8_t tiles[kNumStages][kStageSize];
    auto smem_tiles = utils::PatternVisitor([&](const uint32_t& i) { return tiles[i]; });

    const int tile = static_cast<int>(blockIdx.x);
    int begin, end;
    const int expert = kWithInlinePlan
        ? sched::sm80::get_inline_compact_expert<kNumThreads, BLOCK_M>(p, tile, begin, end)
        : sched::sm80::get_compact_expert<BLOCK_M>(p, tile, begin, end);
    if (expert < 0)
        return;

    const int first_col = static_cast<int>(blockIdx.y) * BLOCK_N;
    const int k_tiles = ceil_div(p.k, BLOCK_K);
    // All K stages fit in static SMEM simultaneously: issue every cp.async then wait once.
    #pragma unroll
    for (int q = 0; q < kNumStages; ++ q) {
        if (q < k_tiles) {
            copy_stage<BLOCK_M, BLOCK_N, BLOCK_K, kNumThreads>(
                smem_tiles[q], p, expert, begin, end, first_col, q * BLOCK_K);
        }
    }
    cute::cp_async_wait<0>();
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int acc[BLOCK_M / 8][4] = {};
    #pragma unroll
    for (int q = 0; q < kNumStages; ++ q) {
        if (q >= k_tiles)
            break;
        #pragma unroll
        for (int k = 0; k < BLOCK_K; k += 32) {
            uint32_t a[4];
            mma::sm80::load_a_fragment<BLOCK_K>(a, smem_tiles[q], warp * 16, k);
            #pragma unroll
            // Direct register-to-global epilogue reversing `W @ A.T` m16n8k32 accumulator layout:
            //   - `lane >> 2` (groupID 0..7) + `(elt & 2) << 2` (+8 if elt in {2,3}) -> weight col `n`.
            //   - `(lane & 3) * 2 + (elt & 1)` -> token row offset within the 8-row M-group.
            //   - Dequantizes `float(acc) * p.as[row] * p.bs[expert, col]` in FP32, rounds once to BF16,
            //     and optionally scatters `float(out) * p.route_weights[route]` to `p.routed_out[route, col]`.
            for (int group = 0; group < BLOCK_M / 8; ++ group) {
                uint32_t b[2];
                mma::sm80::load_b_fragment<BLOCK_K>(b, smem_tiles[q], BLOCK_N + group * 8, k);
                mma::sm80::INT8MMA::fma(acc[group], a, b);
            }
        }
    }
    // Dequantize int32 accumulators (per-row `p.as` * per-channel `p.bs`), round to BF16,
    // and optionally scatter-weight directly into FP32 `p.routed_out`.
    const int out_col = first_col + warp * 16 + (lane >> 2);
    #pragma unroll
    for (int group = 0; group < BLOCK_M / 8; ++ group) {
        #pragma unroll
        for (int elt = 0; elt < 4; ++ elt) {
            const int row = begin + 8 * group + (lane & 3) * 2 + (elt & 1);
            const int col = out_col + ((elt & 2) << 2);
            if (row < end and col < p.n) {
                const float scaled = __fmul_rn(__int2float_rn(acc[group][elt]), p.as[row]);
                const float result = __fmul_rn(scaled, p.bs[int64_t(expert) * p.n + col]);
                const auto rounded = __float2bfloat16_rn(result);
                if constexpr (kIsRouted) {
                    const int route = p.route_slots[row];
                    if (unsigned(route) < unsigned(p.m)) {
                        p.routed_out[int64_t(route) * p.n + col] =
                            __fmul_rn(__bfloat162float(rounded), p.route_weights[route]);
                    }
                } else {
                    p.out[int64_t(row) * p.n + col] = rounded;
                }
            }
        }
    }
#endif
}

// Kernel 2: Medium-batch short-K kernel (`64x128`, 8 warps, `K <= 192`).
// Reuses the SMEM tile buffer as a bank-conflict-swizzled BF16 staging buffer for coalesced 16B stores.
template <int BLOCK_M, int BLOCK_N>
CUTLASS_GLOBAL __launch_bounds__(256) void
// Kernel 2: `ShortK` medium-M Decode/small-Prefill GEMM (`BLOCK_K = 64, kNumStages = 3, 256 threads`).
//
// Differences from `ShortKNarrow`:
//   - Uses a 2x4 warp grid (8 warps, e.g., `BLOCK_M=64, BLOCK_N=128` -> `32x32` MMA per warp).
//   - Retains the single `cp_async_wait<0>()` + single `__syncthreads()` full-K preload.
//   - Unlike `ShortKNarrow`, wider output (`BLOCK_N=128`) would make scalar BF16 stores uncoalesced,
//     so after `__syncthreads()`, SMEM `tiles` is repurposed as an XOR-swizzled `uint32_t` BF16
//     staging buffer (`local_col ^ ((local_row & 7) * 4)`) so final writes emit 128-bit `int4`
//     (8 x BF16) coalesced global stores.
sm80_m_grouped_int8_short_k_gemm_impl(Problem p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int BLOCK_K = 64;
    constexpr int kNumStages = 3;
    constexpr int kNumWarps = 8;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWarpM = BLOCK_M / 2;
    constexpr int kWarpN = BLOCK_N / 4;
    constexpr int kStageSize = (BLOCK_M + BLOCK_N) * BLOCK_K;
    __shared__ alignas(16) int8_t tiles[kNumStages][kStageSize];
    auto smem_tiles = utils::PatternVisitor([&](const uint32_t& i) { return tiles[i]; });

    const int tile = static_cast<int>(blockIdx.x);
    int begin, end;
    const int expert = sched::sm80::get_compact_expert<BLOCK_M>(p, tile, begin, end);
    if (expert < 0)
        return;

    const int first_col = static_cast<int>(blockIdx.y) * BLOCK_N;
    const int k_tiles = p.k / BLOCK_K;
    // NOTES: With short K every stage fits in SMEM; issue all copies before a single barrier.
    #pragma unroll
    for (int q = 0; q < kNumStages; ++ q)
        if (q < k_tiles)
            copy_stage<BLOCK_M, BLOCK_N, BLOCK_K, kNumThreads>(
                smem_tiles[q], p, expert, begin, end, first_col, q * BLOCK_K);
    cute::cp_async_wait<0>();
    __syncthreads();

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warp_m = (warp >> 2) * kWarpM;
    const int warp_n = (warp & 3) * kWarpN;
    int acc[kWarpM / 16][kWarpN / 8][4] = {};
    #pragma unroll
    for (int q = 0; q < kNumStages; ++ q) {
        if (q >= k_tiles)
            break;
        #pragma unroll
        for (int k = 0; k < BLOCK_K; k += 32) {
            uint32_t a[kWarpM / 16][4], b[kWarpN / 8][2];
            #pragma unroll
            for (int m = 0; m < kWarpM / 16; ++ m)
                mma::sm80::load_a_fragment<BLOCK_K>(a[m], smem_tiles[q], BLOCK_N + warp_m + m * 16, k);
            #pragma unroll
            for (int n = 0; n < kWarpN / 8; ++ n)
                mma::sm80::load_b_fragment<BLOCK_K>(b[n], smem_tiles[q], warp_n + n * 8, k);
            #pragma unroll
            for (int m = 0; m < kWarpM / 16; ++ m)
                #pragma unroll
                for (int n = 0; n < kWarpN / 8; ++ n)
                    mma::sm80::INT8MMA::fma(acc[m][n], a[m], b[n]);
        }
    }
    // Wait before repurposing SMEM `tiles` as BF16 epilogue staging (`uint32_t` = 2 BF16s).
    __syncthreads();
    auto* out_stage = reinterpret_cast<uint32_t (*)[BLOCK_N / 2]>(tiles);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    #pragma unroll
    for (int n = 0; n < kWarpN / 8; ++ n) {
        const int col = first_col + warp_n + 8 * n + (lane & 3) * 2;
        if (col >= p.n)
            continue;
        const float2 bs = *reinterpret_cast<const float2*>(p.bs + int64_t(expert) * p.n + col);
        #pragma unroll
        for (int m = 0; m < kWarpM / 16; ++ m) {
            #pragma unroll
            for (int half = 0; half < 2; ++ half) {
                const int row = begin + warp_m + 16 * m + (lane >> 2) + half * 8;
                if (row >= end)
                    continue;
                const float scale = p.as[row];
                const float left = __fmul_rn(__fmul_rn(__int2float_rn(acc[m][n][half * 2]), scale), bs.x);
                const float right = __fmul_rn(__fmul_rn(__int2float_rn(acc[m][n][half * 2 + 1]), scale), bs.y);
                __nv_bfloat162 pair = __floats2bfloat162_rn(left, right);
                const int local_row = row - begin;
                const int local_col = (col - first_col) / 2;
                out_stage[local_row][local_col ^ ((local_row & 7) * 4)] =
                    *reinterpret_cast<uint32_t*>(&pair);
            }
        }
    }
    __syncthreads();
    constexpr int kRowVec = BLOCK_N / 8;
    for (int i = static_cast<int>(threadIdx.x); i < BLOCK_M * kRowVec; i += kNumThreads) {
        const int r = i / kRowVec, c = i % kRowVec * 8;
        if (begin + r < end and first_col + c < p.n) {
            const int slot = (c / 2) ^ ((r & 7) * 4);
            const int4 value = *reinterpret_cast<const int4*>(&out_stage[r][slot]);
            auto* dst = reinterpret_cast<int4*>(p.out + int64_t(begin + r) * p.n + first_col + c);
            *dst = value;
        }
    }
#endif
}

// Kernel 3: High-throughput 8-warp dynamic-SMEM (>48 KiB) Prefill grouped INT8 GEMM.
// Key optimizations:
// - `kWithSwizzle`: 2D L2 CTA swizzle (`kGroupM=8`) to maximize weight L2 cache reuse across M tiles
// - `kWithGatherA`: outer-loop token lookup via `p.route_slots` eliminating 6x activation scatter
// - Precomputed base pointers and SMEM offsets hoisted outside the K-loop
// - Ping-pong register double buffering (`a[2]/b[2]`) overlapping `ldmatrix` with MMA for `BLOCK_K == 128`
// - `kIsShortK`: staggered `cp_async_wait<N-1..0>` drain overlapping async loads with MMA
// - `ptx::st_global_cs` cache-streaming stores in epilogue to keep L2 clean
template <int BLOCK_M, int BLOCK_N, int BLOCK_K, int kNumStages, bool kIsShortK, bool kWithSwizzle, bool kWithGatherA>
CUTLASS_GLOBAL __launch_bounds__(256) void
// Kernel 3: High-throughput 8-warp `Prefill` GEMM (`BLOCK_K = 64` or `128`, dynamic SMEM).
//
// Five stacked Ampere micro-architectural optimizations:
//   1. Dynamic SMEM (`extern __shared__ int4 smem_vec[]`): unlocks > 48 KiB SMEM on SM80
//      (72 KiB/CTA x 2 CTAs/SM or multi-stage `BLOCK_K=128`) without exceeding static limits.
//   2. 2D L2 Cache Swizzling (`kWithSwizzle`, `kGroupM = 8`): orders CTAs in vertical groups of
//      8 consecutive M-tiles sweeping across all N-columns, keeping the shared expert weight tile
//      `B[expert, first_col:first_col+BLOCK_N, :]` pinned in L2 across up to 8 concurrent CTAs.
//   3. Zero-loop-overhead `GatherA` (`kWithGatherA`): resolves `src_row = p.route_slots[a_row]`
//      ONCE before the K-loop when precomputing `a_ptr[kAIters]`; inside K, loads remain 100%
//      contiguous 16B `cp.async.cg` along K while reading 1x compacted tokens instead of 6x copies.
//   4. Register fragment double buffering (`kDoubleBuf = (BLOCK_K == 128)`): alternates `a[0]/a[1]`
//      and `b[0]/b[1]` across K=32 sub-steps to overlap `ldmatrix` latency with `mma.sync`.
//   5. Streaming global stores (`ptx::st_global_cs`): marks written `p.y` cache lines evict-first
//      so epilogue write traffic never pollutes L2 activation/weight residency.
sm80_m_grouped_int8_prefill_gemm_impl(Problem p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    DG_STATIC_ASSERT(BLOCK_M == 64 or BLOCK_M == 128, "prefill_gemm supports BLOCK_M 64 or 128");
    DG_STATIC_ASSERT(BLOCK_N == 64 or BLOCK_N == 128 or BLOCK_N == 256, "prefill_gemm supports BLOCK_N 64, 128 or 256");
    DG_STATIC_ASSERT(BLOCK_K == 64 or BLOCK_K == 128, "prefill_gemm supports BLOCK_K 64 or 128");
    DG_STATIC_ASSERT(kNumStages == 3 or kNumStages == 4, "prefill_gemm supports 3 or 4 stages");
    constexpr int kNumWarps = 8;
    constexpr int kNumThreads = kNumWarps * 32;
    constexpr int kWarpCols = BLOCK_N >= 128 ? 4 : 2;
    constexpr int kWarpRows = kNumWarps / kWarpCols;
    constexpr int kWarpM = BLOCK_M / kWarpRows;
    constexpr int kWarpN = BLOCK_N / kWarpCols;
    constexpr int kStageSize = (BLOCK_M + BLOCK_N) * BLOCK_K;

    extern __shared__ int4 smem_vec[];
    auto* smem = reinterpret_cast<int8_t*>(smem_vec);
    auto stage_ptr = [&](const int s) -> int8_t* { return smem + s * kStageSize; };

    int tile, first_col;
    // 2D L2 Cache CTA Swizzling (`kGroupM = 8`):
    //   Map 1D `blockIdx.x` to `(tile, first_col)` in `kGroupM x n_tiles` macro-tiles.
    //   Within a macro-tile, consecutive `blockIdx.x` values advance along M (`in_group % group_m`)
    //   for fixed N (`in_group / group_m`) so CTAs running concurrently on the SM array hit the
    //   exact same L2 lines of weight B (`[expert, first_col..first_col+BLOCK_N, :]`) and neighboring
    //   rows of A, instead of flushing L2 across distant expert weights.
    if constexpr (kWithSwizzle) {
        // Group consecutive N-columns across `kGroupM=8` M-tiles so concurrent CTAs share expert B weights in L2.
        constexpr int kGroupM = 8;
        const int n_tiles = ceil_div(p.n, BLOCK_N);
        const int m_tiles = static_cast<int>(gridDim.x) / n_tiles;
        const int pid = static_cast<int>(blockIdx.x);
        const int group_blocks = kGroupM * n_tiles;
        const int group_id = pid / group_blocks;
        const int first_m = group_id * kGroupM;
        const int group_m = min(m_tiles - first_m, kGroupM);
        const int in_group = pid % group_blocks;
        tile = first_m + (in_group % group_m);
        first_col = (in_group / group_m) * BLOCK_N;
    } else {
        tile = static_cast<int>(blockIdx.x);
        first_col = static_cast<int>(blockIdx.y) * BLOCK_N;
    }

    int begin, end;
    const int expert = sched::sm80::get_compact_expert<BLOCK_M>(p, tile, begin, end);
    if (expert < 0)
        return;

    const int k_tiles = p.k / BLOCK_K;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warp_m = (warp / kWarpCols) * kWarpM;
    const int warp_n = (warp % kWarpCols) * kWarpN;
    int acc[kWarpM / 16][kWarpN / 8][4] = {};

    // NOTES: Precompute global/shared base pointers once outside the K-loop
    // so the inner loop advances only by linear `k_offset` (zero index arithmetic or GatherA overhead inside K).
    constexpr int kStrips = BLOCK_K / 16;
    constexpr int kRowStride = kNumThreads / kStrips;
    constexpr int kBIters = BLOCK_N / kRowStride;
    constexpr int kAIters = BLOCK_M / kRowStride;
    const int copy_col = (static_cast<int>(threadIdx.x) & (kStrips - 1)) * 16;
    const int copy_row0 = static_cast<int>(threadIdx.x) / kStrips;
    const int b_smem0 = mma::sm80::get_swizzled_smem_offset<BLOCK_K>(copy_row0, copy_col);
    const int a_smem0 = mma::sm80::get_swizzled_smem_offset<BLOCK_K>(BLOCK_N + copy_row0, copy_col);

    const int8_t* b_ptr[kBIters];
    bool b_valid[kBIters];
    #pragma unroll
    for (int i = 0; i < kBIters; ++ i) {
        const int out_col = first_col + copy_row0 + i * kRowStride;
        b_valid[i] = out_col < p.n;
        b_ptr[i] = b_valid[i] ? (p.b + (int64_t(expert) * p.n + out_col) * p.k + copy_col) : p.b;
    }
    const int8_t* a_ptr[kAIters];
    bool a_valid[kAIters];
    #pragma unroll
    for (int i = 0; i < kAIters; ++ i) {
        const int a_row = begin + copy_row0 + i * kRowStride;
        a_valid[i] = a_row < end;
        const int src_row = (kWithGatherA and a_valid[i]) ? p.route_slots[a_row] : a_row;
        a_ptr[i] = a_valid[i] ? (p.a + int64_t(src_row) * p.k + copy_col) : p.a;
    }

    auto copy_k_tile = [&](int8_t* stage, const int k_offset) {
        #pragma unroll
        for (int i = 0; i < kBIters; ++ i) {
            ptx::cp_async_zfill_16(stage + b_smem0 + i * kRowStride * BLOCK_K,
                                   b_valid[i] ? (b_ptr[i] + k_offset) : p.b, b_valid[i]);
        }
        #pragma unroll
        for (int i = 0; i < kAIters; ++ i) {
            ptx::cp_async_zfill_16(stage + a_smem0 + i * kRowStride * BLOCK_K,
                                   a_valid[i] ? (a_ptr[i] + k_offset) : p.a, a_valid[i]);
        }
        cute::cp_async_fence();
    };

    // Double-buffer register fragments when BLOCK_K=128 to overlap ldmatrix latency with MMA.
    constexpr bool kDoubleBuf = (BLOCK_K == 128);
    auto compute_stage = [&](const int8_t* data) {
        if constexpr (kDoubleBuf) {
            constexpr int kSteps = BLOCK_K / 32;
            uint32_t a[2][kWarpM / 16][4], b[2][kWarpN / 8][2];
            #pragma unroll
            for (int m = 0; m < kWarpM / 16; ++ m)
                mma::sm80::load_a_fragment<BLOCK_K>(a[0][m], data, BLOCK_N + warp_m + m * 16, 0);
            #pragma unroll
            for (int n = 0; n < kWarpN / 8; ++ n)
                mma::sm80::load_b_fragment<BLOCK_K>(b[0][n], data, warp_n + n * 8, 0);
            #pragma unroll
            for (int step = 0; step < kSteps; ++ step) {
                const int cur = step & 1;
                if (step + 1 < kSteps) {
                    const int nxt = cur ^ 1;
                    #pragma unroll
                    for (int m = 0; m < kWarpM / 16; ++ m)
                        mma::sm80::load_a_fragment<BLOCK_K>(a[nxt][m], data, BLOCK_N + warp_m + m * 16, (step + 1) * 32);
                    #pragma unroll
                    for (int n = 0; n < kWarpN / 8; ++ n)
                        mma::sm80::load_b_fragment<BLOCK_K>(b[nxt][n], data, warp_n + n * 8, (step + 1) * 32);
                }
                #pragma unroll
                for (int m = 0; m < kWarpM / 16; ++ m)
                    #pragma unroll
                    for (int n = 0; n < kWarpN / 8; ++ n)
                        mma::sm80::INT8MMA::fma(acc[m][n], a[cur][m], b[cur][n]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < BLOCK_K; k += 32) {
                uint32_t a[kWarpM / 16][4], b[kWarpN / 8][2];
                #pragma unroll
                for (int m = 0; m < kWarpM / 16; ++ m)
                    mma::sm80::load_a_fragment<BLOCK_K>(a[m], data, BLOCK_N + warp_m + m * 16, k);
                #pragma unroll
                for (int n = 0; n < kWarpN / 8; ++ n)
                    mma::sm80::load_b_fragment<BLOCK_K>(b[n], data, warp_n + n * 8, k);
                #pragma unroll
                for (int m = 0; m < kWarpM / 16; ++ m)
                    #pragma unroll
                    for (int n = 0; n < kWarpN / 8; ++ n)
                        mma::sm80::INT8MMA::fma(acc[m][n], a[m], b[n]);
            }
        }
    };

    // Staged async pipeline schedules:
    //   - `kIsShortK && k_tiles == kNumStages` (exact match, e.g. K=256 with BLOCK_K=64, 4 stages):
    //     Issue ALL stages up front, then peel them with staggered `cp_async_wait<N-1>, ..., <0>`
    //     so compute on stage 0 begins immediately while stages 1..N-1 finish in flight.
    //   - General steady-state K-loop: prime `kNumStages - 1` stages, then hold at most
    //     `kNumStages - 2` in-flight async groups per iteration before overwriting stage
    //     `(s + kNumStages - 1) % kNumStages` with `next_q`.
    if constexpr (kIsShortK) {
        if (k_tiles == kNumStages) {
            #pragma unroll
            for (int q = 0; q < kNumStages; ++ q)
                copy_k_tile(stage_ptr(q), q * BLOCK_K);
            if constexpr (kNumStages == 3) {
                cute::cp_async_wait<2>(); __syncthreads(); compute_stage(stage_ptr(0));
                cute::cp_async_wait<1>(); __syncthreads(); compute_stage(stage_ptr(1));
                cute::cp_async_wait<0>(); __syncthreads(); compute_stage(stage_ptr(2));
            } else {
                cute::cp_async_wait<3>(); __syncthreads(); compute_stage(stage_ptr(0));
                cute::cp_async_wait<2>(); __syncthreads(); compute_stage(stage_ptr(1));
                cute::cp_async_wait<1>(); __syncthreads(); compute_stage(stage_ptr(2));
                cute::cp_async_wait<0>(); __syncthreads(); compute_stage(stage_ptr(3));
            }
        } else {
            #pragma unroll
            for (int q = 0; q < kNumStages; ++ q)
                if (q < k_tiles)
                    copy_k_tile(stage_ptr(q), q * BLOCK_K);
            cute::cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < kNumStages; ++ q)
                if (q < k_tiles)
                    compute_stage(stage_ptr(q));
        }
    } else {
        #pragma unroll
        for (int s = 0; s < kNumStages - 1; ++ s)
            copy_k_tile(stage_ptr(s), s * BLOCK_K);
        for (int q = 0; q < k_tiles; q += kNumStages) {
            #pragma unroll
            for (int s = 0; s < kNumStages; ++ s) {
                const int cur_q = q + s;
                if (cur_q >= k_tiles)
                    break;
                const int next_q = cur_q + kNumStages - 1;
                if (next_q < k_tiles) {
                    cute::cp_async_wait<kNumStages - 2>();
                    __syncthreads();
                    copy_k_tile(stage_ptr((s + kNumStages - 1) % kNumStages), next_q * BLOCK_K);
                } else {
                    cute::cp_async_wait<0>();
                    __syncthreads();
                }
                compute_stage(stage_ptr(s));
            }
        }
    }

    __syncthreads();
    auto* out_stage = reinterpret_cast<uint32_t (*)[BLOCK_N / 2]>(smem);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    // Prefetch per-token activation scales once per M-subtile row instead of inside N-loop.
    float as_reg[kWarpM / 16][2];
    #pragma unroll
    for (int m = 0; m < kWarpM / 16; ++ m) {
        #pragma unroll
        for (int half = 0; half < 2; ++ half) {
            const int row = begin + warp_m + 16 * m + (lane >> 2) + half * 8;
            if (row < end) {
                const int src_row = kWithGatherA ? p.route_slots[row] : row;
                as_reg[m][half] = p.as[src_row];
            } else {
                as_reg[m][half] = 0.0f;
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < kWarpN / 8; ++ n) {
        const int col = first_col + warp_n + 8 * n + (lane & 3) * 2;
        if (col >= p.n)
            continue;
        const float2 bs = *reinterpret_cast<const float2*>(p.bs + int64_t(expert) * p.n + col);
        #pragma unroll
        for (int m = 0; m < kWarpM / 16; ++ m) {
            const float scale0 = as_reg[m][0];
            const float scale1 = as_reg[m][1];
            #pragma unroll
            for (int half = 0; half < 2; ++ half) {
                const int row = begin + warp_m + 16 * m + (lane >> 2) + half * 8;
                if (row >= end)
                    continue;
                const float scale = (half == 0) ? scale0 : scale1;
                const float left = __fmul_rn(__fmul_rn(__int2float_rn(acc[m][n][half * 2]), scale), bs.x);
                const float right = __fmul_rn(__fmul_rn(__int2float_rn(acc[m][n][half * 2 + 1]), scale), bs.y);
                __nv_bfloat162 pair = __floats2bfloat162_rn(left, right);
                const int local_row = row - begin;
                const int local_col = (col - first_col) / 2;
                out_stage[local_row][local_col ^ ((local_row & 7) * 4)] =
                    *reinterpret_cast<uint32_t*>(&pair);
            }
        }
    }
    __syncthreads();
    constexpr int kRowVec = BLOCK_N / 8;
    for (int i = static_cast<int>(threadIdx.x); i < BLOCK_M * kRowVec; i += kNumThreads) {
        const int r = i / kRowVec, c = i % kRowVec * 8;
        if (begin + r < end and first_col + c < p.n) {
            const int slot = (c / 2) ^ ((r & 7) * 4);
            const uint4 value = *reinterpret_cast<const uint4*>(&out_stage[r][slot]);
            ptx::st_global_cs(p.out + int64_t(begin + r) * p.n + first_col + c, value);
        }
    }
#endif
}

// Helper for General Kernel 4 (`BLOCK_K > 0`) executing staged `cp.async` + swizzled SMEM MMA.
//
// Register-pressure trade-off (`kUseDirectReg = (kNumRowGroups >= 8)`):
//   - Large `BLOCK_M` (`kNumRowGroups >= 8`, i.e., >= 64 rows/CTA) would consume too many live
//     registers holding `ldmatrix` fragments for every group; packing `int32` scalars directly from
//     swizzled SMEM for the B activation operand trims register pressure to avoid spilling.
//   - Smaller row groups (`< 8`) use warp-wide `ldmatrix.x4` / `ldmatrix.x2`.
//   - Also applies the `BLOCK_K == 64 && k_tiles <= kNumStages` 1-barrier preload shortcut.
template <int kNumRowGroups, int kNumWarps, int BLOCK_K>
CUTLASS_DEVICE void
sm80_staged_int8_mma(const Problem& p, const int expert, const int begin, const int end, int (&acc)[kNumRowGroups][4]) {
    constexpr int BLOCK_M = kNumRowGroups * 8;
    constexpr int BLOCK_N = kNumWarps * 16;
    constexpr int kStageSize = (BLOCK_M + BLOCK_N) * BLOCK_K;
    constexpr int kNumStages = 3;
    __shared__ alignas(16) int8_t tiles[kNumStages][kStageSize];
    auto smem_tiles = utils::PatternVisitor([&](const uint32_t& i) { return tiles[i]; });

    const int first_col = static_cast<int>(blockIdx.y) * BLOCK_N;
    const int k_tiles = ceil_div(p.k, BLOCK_K);
    auto compute_stage = [&](const int8_t* data) {
        #pragma unroll
        for (int k = 0; k < BLOCK_K; k += 32) {
            if constexpr (kNumRowGroups >= 8) {
                // NOTES: Wide tiles have enough regular shared transactions at this geometry;
                // scalar fragments avoid the ldmatrix register pressure.
                const int lane = static_cast<int>(threadIdx.x) & 31;
                const int row = (static_cast<int>(threadIdx.x) >> 5) * 16 + (lane >> 2);
                const int byte = k + (lane & 3) * 4;
                auto load_word = [&](const int r, const int c) {
                    return *reinterpret_cast<const uint32_t*>(data + mma::sm80::get_swizzled_smem_offset<BLOCK_K>(r, c));
                };
                const uint32_t a[4] = {
                    load_word(row, byte), load_word(row + 8, byte),
                    load_word(row, byte + 16), load_word(row + 8, byte + 16),
                };
                #pragma unroll
                for (int group = 0; group < kNumRowGroups; ++ group) {
                    const int x_row = BLOCK_N + group * 8 + (lane >> 2);
                    const uint32_t b[2] = {load_word(x_row, byte), load_word(x_row, byte + 16)};
                    mma::sm80::INT8MMA::fma(acc[group], a, b);
                }
            } else {
                uint32_t a[4];
                mma::sm80::load_a_fragment<BLOCK_K>(a, data, (static_cast<int>(threadIdx.x) >> 5) * 16, k);
                #pragma unroll
                for (int group = 0; group < kNumRowGroups; ++ group) {
                    uint32_t b[2];
                    mma::sm80::load_b_fragment<BLOCK_K>(b, data, BLOCK_N + group * 8, k);
                    mma::sm80::INT8MMA::fma(acc[group], a, b);
                }
            }
        }
    };
    if constexpr (BLOCK_K == 64) {
        if (k_tiles <= kNumStages) {
            #pragma unroll
            for (int q = 0; q < kNumStages; ++ q)
                if (q < k_tiles)
                    copy_stage<BLOCK_M, BLOCK_N, BLOCK_K, kNumWarps * 32>(
                        smem_tiles[q], p, expert, begin, end, first_col, q * BLOCK_K);
            cute::cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < kNumStages; ++ q)
                if (q < k_tiles)
                    compute_stage(smem_tiles[q]);
            return;
        }
    }
    #pragma unroll
    for (int q = 0; q < kNumStages - 1; ++ q)
        copy_stage<BLOCK_M, BLOCK_N, BLOCK_K, kNumWarps * 32>(
            smem_tiles[q], p, expert, begin, end, first_col, q * BLOCK_K);
    int stage = 0;
    for (int q = 0; q < k_tiles; ++ q) {
        cute::cp_async_wait<1>();
        __syncthreads();
        const int future_stage = stage == 0 ? kNumStages - 1 : stage - 1;
        copy_stage<BLOCK_M, BLOCK_N, BLOCK_K, kNumWarps * 32>(
            smem_tiles[future_stage], p, expert, begin, end, first_col, (q + kNumStages - 1) * BLOCK_K);
        compute_stage(smem_tiles[stage]);
        __syncthreads();
        stage = stage == kNumStages - 1 ? 0 : stage + 1;
    }
    cute::cp_async_wait<0>();
}

// Kernel 4: General SM80 grouped INT8 GEMM covering all 4 layouts (Compact/Labeled/Contiguous/Masked),
// staged (`BLOCK_K > 0`) or direct-register (`BLOCK_K == 0`), InlinePlan, and optional routed output.
template <Layout kLayout, int kNumRowGroups, int kNumWarps, bool kIsAligned,
          int BLOCK_K = 0, bool kWithInlinePlan = false, bool kIsRouted = false>
CUTLASS_GLOBAL __launch_bounds__(kNumWarps * 32) void
sm80_m_grouped_int8_gemm_impl(Problem p) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int BLOCK_M = kNumRowGroups * 8;
    constexpr int BLOCK_N = kNumWarps * 16;
    const int tile = static_cast<int>(blockIdx.x);
    int expert, begin, end;
    if constexpr (kWithInlinePlan) {
        expert = sched::sm80::get_inline_compact_expert<kNumWarps * 32, BLOCK_M>(p, tile, begin, end);
        if (expert < 0)
            return;
    } else if constexpr (kLayout == Compact) {
        expert = sched::sm80::get_compact_expert<BLOCK_M>(p, tile, begin, end);
        if (expert < 0)
            return;
    } else if constexpr (kLayout == Masked) {
        expert = static_cast<int>(blockIdx.z);
        const int local_begin = tile * BLOCK_M;
        const int local_end = min(p.metadata[expert], p.m);
        if (local_begin >= local_end)
            return;
        begin = expert * p.m + local_begin;
        end = expert * p.m + local_end;
    } else {
        begin = tile;
        end = tile + 1;
        expert = p.metadata[tile];
        if (expert < 0 or expert >= p.experts) {
            if constexpr (kLayout == Contiguous)
                for (int col = static_cast<int>(blockIdx.y) * BLOCK_N + static_cast<int>(threadIdx.x);
                     col < min((static_cast<int>(blockIdx.y) + 1) * BLOCK_N, p.n); col += static_cast<int>(blockDim.x))
                    p.out[int64_t(begin) * p.n + col] = __float2bfloat16(0.0f);
            return;
        }
    }

    // NOTES: W @ A.T places the narrow token tile on the eight-column MMA axis.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lane_row = lane >> 2;
    const int byte = (lane & 3) * 4;
    const int out_col = static_cast<int>(blockIdx.y) * BLOCK_N + (static_cast<int>(threadIdx.x) >> 5) * 16 + lane_row;
    int acc[kNumRowGroups][4] = {};
    if constexpr (BLOCK_K > 0) {
        sm80_staged_int8_mma<kNumRowGroups, kNumWarps, BLOCK_K>(p, expert, begin, end, acc);
    } else {
        const int8_t* w0 = p.b + (int64_t(expert) * p.n + min(out_col, p.n - 1)) * p.k;
        const int8_t* w1 = p.b + (int64_t(expert) * p.n + min(out_col + 8, p.n - 1)) * p.k;
        const bool valid_w0 = out_col < p.n, valid_w1 = out_col + 8 < p.n;
        const int8_t* x[kNumRowGroups];
        bool valid_x[kNumRowGroups];
        #pragma unroll
        for (int group = 0; group < kNumRowGroups; ++ group) {
            const int row = begin + 8 * group + lane_row;
            valid_x[group] = row < end;
            x[group] = p.a + int64_t(valid_x[group] ? row : begin) * p.k;
        }
        #pragma unroll 4
        for (int k = 0; k < p.k; k += 32) {
            const int offset = k + byte;
            const uint32_t a[4] = {
                load_fragment<kIsAligned>(w0, offset, p.k, valid_w0),
                load_fragment<kIsAligned>(w1, offset, p.k, valid_w1),
                load_fragment<kIsAligned>(w0, offset + 16, p.k, valid_w0),
                load_fragment<kIsAligned>(w1, offset + 16, p.k, valid_w1),
            };
            #pragma unroll
            for (int group = 0; group < kNumRowGroups; ++ group) {
                const uint32_t b[2] = {
                    load_fragment<kIsAligned>(x[group], offset, p.k, valid_x[group]),
                    load_fragment<kIsAligned>(x[group], offset + 16, p.k, valid_x[group]),
                };
                mma::sm80::INT8MMA::fma(acc[group], a, b);
            }
        }
    }
    #pragma unroll
    for (int group = 0; group < kNumRowGroups; ++ group) {
        #pragma unroll
        for (int elt = 0; elt < 4; ++ elt) {
            const int row = begin + 8 * group + (lane & 3) * 2 + (elt & 1);
            const int col = out_col + ((elt & 2) << 2);
            if (row < end and col < p.n) {
                const float scaled = __fmul_rn(__int2float_rn(acc[group][elt]), p.as[row]);
                const float result = __fmul_rn(scaled, p.bs[int64_t(expert) * p.n + col]);
                const auto rounded = __float2bfloat16_rn(result);
                if constexpr (kIsRouted) {
                    const int route = p.route_slots[row];
                    if (unsigned(route) < unsigned(p.m))
                        p.routed_out[int64_t(route) * p.n + col] =
                            __fmul_rn(__bfloat162float(rounded), p.route_weights[route]);
                } else {
                    p.out[int64_t(row) * p.n + col] = rounded;
                }
            }
        }
    }
#endif
}

}  // namespace deep_gemm::sm80
