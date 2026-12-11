// SM80 INT8 Tensor Core MMA wrapper (`mma.sync.m16n8k32.s8`), `ldmatrix` fragment loaders,
// and bank-conflict-free shared-memory XOR swizzle helpers.
#pragma once

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::mma::sm80 {

// Wrapper around Ampere native integer tensor core instruction:
//   `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`SM80_16x8x32_S32S8S8S32_TN`).
//
// Operand-swap convention (W @ A.T instead of A @ W.T):
//   SM80 MoE decode has very few tokens per expert (often 1..8 rows in M). Mapping M onto
//   the 16-row MMA A operand would waste half the tile on empty padding. Instead, kernels bind
//   weight B[n, k] (16 rows per MMA step) to hardware operand A (`a[4]`) and activation
//   A[m, k] (8 rows per MMA step) to hardware operand B (`b[2]`), shrinking the native token
//   tile granularity from M=16 down to M=8.
//
// Register-to-matrix layout for D = A_mma[16, 32] * B_mma[8, 32]^T per 32-thread warp:
//   Let group = lane / 4 in [0..7], tid = lane % 4 in [0..3].
//   Each thread holds 4 x int32 accumulators `acc[0..3]` representing 2 weights x 2 tokens:
//     - Weight row (M_mma = N_gemm):  `row = (i < 2) ? group : group + 8`
//     - Token col  (N_mma = M_gemm):  `col = tid * 2 + (i & 1)`
//   Epilogues reverse this mapping cleanly without cross-lane shuffles when writing Y[m, n].
struct INT8MMA {
    using MMA = cute::SM80_16x8x32_S32S8S8S32_TN;
    static constexpr int M = 16;
    static constexpr int N = 8;
    static constexpr int K = 32;

    CUTLASS_DEVICE static void
    fma(int (&acc)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
        uint32_t d0 = static_cast<uint32_t>(acc[0]);
        uint32_t d1 = static_cast<uint32_t>(acc[1]);
        uint32_t d2 = static_cast<uint32_t>(acc[2]);
        uint32_t d3 = static_cast<uint32_t>(acc[3]);
        MMA::fma(d0, d1, d2, d3,
                 a[0], a[1], a[2], a[3],
                 b[0], b[1],
                 d0, d1, d2, d3);
        acc[0] = static_cast<int>(d0);
        acc[1] = static_cast<int>(d1);
        acc[2] = static_cast<int>(d2);
        acc[3] = static_cast<int>(d3);
    }
};

// Map logical `(row, k)` in int8 bytes to a conflict-free SMEM byte offset aligned to 16B.
//
// Ampere SMEM hardware geometry:
//   - 32 banks x 4 bytes = 128B full bank bandwidth per cycle.
//   - Both `cp.async.cg` (16B writes) and `ldmatrix` (16B reads per lane) transfer 16B chunks
//     spanning 4 consecutive banks; a group of 8 chunks fills all 32 banks.
//   - Decompose `k` into 16B chunk column `c = k >> 4` and byte-in-chunk `k & 15`.
//
// Bank-conflict elimination proof:
//   - Case `BLOCK_K == 64` (4 chunks/row = 64B = 16 banks/row):
//     Without swizzle, row `r` and row `r + 2` map to the exact same 16 banks, causing 2-way
//     (and across 8 rows, 4-way) bank conflicts during `ldmatrix`. XORing `c` with
//     `(row >> 1) & 3` shifts each pair of rows across the 4 available 16B chunks mod 4:
//     rows {0..7} span all 4 chunks x 16B across both half-banks (32 banks total), yielding
//     zero bank conflicts while preserving 16B coalescing within every single row.
//   - Case `BLOCK_K >= 128` (8+ chunks/row >= 128B):
//     XORing `c` with `row & (BLOCK_K / 16 - 1)` rotates chunk columns by 1 slot per row,
//     guaranteeing all 8 rows read simultaneously by `ldmatrix` land on distinct 16B banks.
template <int BLOCK_K>
CUTLASS_DEVICE int get_swizzled_smem_offset(const int row, const int k) {
    if constexpr (BLOCK_K == 64) {
        return row * BLOCK_K + (((k >> 4) ^ ((row >> 1) & 3)) << 4) + (k & 15);
    } else {
        return row * BLOCK_K + (((k >> 4) ^ (row & (BLOCK_K / 16 - 1))) << 4) + (k & 15);
    }
}

// Warp-wide `ldmatrix.sync.aligned.m8n8.x4.b16` loading a 16x32 int8 MMA operand A fragment.
template <int BLOCK_K>
CUTLASS_DEVICE void
// Load a 16 x 32 int8 operand-A fragment (4 x uint32 regs/thread) via `ldmatrix.m8n8.x4`.
// Lane-to-address assignment for the four 8-row x 16-byte submatrices:
//   - `lane & 15` gives the 16 row pointers across submatrices {0, 1} (rows 0..15).
//   - `(lane >> 4) * 16` splits the warp into two 16-lane halves: lanes 0..15 point to
//     k + 0..15 (first K=16 half), lanes 16..31 point to k + 16..31 (second K=16 half).
// Hardware `ldmatrix.x4` broadcasts and transposes across the warp into MMA `a[0..3]`.
load_a_fragment(uint32_t (&r)[4], const int8_t* smem_stage, const int row, const int k) {
    const int lane = threadIdx.x & 31;
    const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
        smem_stage + get_swizzled_smem_offset<BLOCK_K>(row + (lane & 15), k + ((lane >> 4) * 16)));
    cute::SM75_U32x4_LDSM_N::copy(*ptr, r[0], r[1], r[2], r[3]);
}

// Warp-wide `ldmatrix.sync.aligned.m8n8.x2.b16` loading an 8x32 int8 MMA operand B fragment.
template <int BLOCK_K>
CUTLASS_DEVICE void
// Load an 8 x 32 int8 operand-B fragment (2 x uint32 regs/thread) via `ldmatrix.m8n8.x2`.
// Lane-to-address assignment (`SM75_U32x2_LDSM_N` uses 16 valid lane addresses):
//   - `lane = threadIdx.x & 15` selects 8 rows (`lane & 7`) x 2 K-halves (`(lane >> 3) * 16`):
//     lanes 0..7 point to k + 0..15, lanes 8..15 point to k + 16..31.
//   - Masking with `& 15` mirrors lanes 16..31 safely; hardware ignores high lanes for x2.
load_b_fragment(uint32_t (&r)[2], const int8_t* smem_stage, const int row, const int k) {
    const int lane = threadIdx.x & 15;
    const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
        smem_stage + get_swizzled_smem_offset<BLOCK_K>(row + (lane & 7), k + ((lane >> 3) * 16)));
    cute::SM75_U32x2_LDSM_N::copy(*ptr, r[0], r[1]);
}

}  // namespace deep_gemm::mma::sm80
