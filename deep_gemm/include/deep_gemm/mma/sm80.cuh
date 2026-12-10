#pragma once

#include <cute/arch/copy_sm75.hpp>
#include <cute/arch/mma_sm80.hpp>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>

namespace deep_gemm::mma::sm80 {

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

// NOTES: `BLOCK_K == 64` shifts row swizzle by 1 bit so 8 rows hit all 32 banks cleanly
template <int BLOCK_K>
CUTLASS_DEVICE int get_swizzled_smem_offset(const int row, const int k) {
    if constexpr (BLOCK_K == 64) {
        return row * BLOCK_K + (((k >> 4) ^ ((row >> 1) & 3)) << 4) + (k & 15);
    } else {
        return row * BLOCK_K + (((k >> 4) ^ (row & (BLOCK_K / 16 - 1))) << 4) + (k & 15);
    }
}

template <int BLOCK_K>
CUTLASS_DEVICE void
load_a_fragment(uint32_t (&r)[4], const int8_t* smem_stage, const int row, const int k) {
    const int lane = threadIdx.x & 31;
    const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
        smem_stage + get_swizzled_smem_offset<BLOCK_K>(row + (lane & 15), k + ((lane >> 4) * 16)));
    cute::SM75_U32x4_LDSM_N::copy(*ptr, r[0], r[1], r[2], r[3]);
}

template <int BLOCK_K>
CUTLASS_DEVICE void
load_b_fragment(uint32_t (&r)[2], const int8_t* smem_stage, const int row, const int k) {
    const int lane = threadIdx.x & 15;
    const auto* ptr = reinterpret_cast<const cute::uint128_t*>(
        smem_stage + get_swizzled_smem_offset<BLOCK_K>(row + (lane & 7), k + ((lane >> 3) * 16)));
    cute::SM75_U32x2_LDSM_N::copy(*ptr, r[0], r[1]);
}

}  // namespace deep_gemm::mma::sm80
