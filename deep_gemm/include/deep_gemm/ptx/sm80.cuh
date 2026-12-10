#pragma once

#include <cute/arch/copy_sm80.hpp>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/common/exception.cuh>

#if defined(DG_IN_CUDA_COMPILATION)
namespace deep_gemm::ptx {

static constexpr bool kSM80CpAsyncUseL2Hint = true;

CUTLASS_DEVICE void
cp_async_cg_zfill_16_no_hint(int8_t* smem_dst, const int8_t* gmem_src, const bool pred) {
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem), "l"(gmem_src), "r"(pred ? 16 : 0));
}

CUTLASS_DEVICE void
cp_async_zfill_16(int8_t* smem_dst, const int8_t* gmem_src, const bool pred) {
    if constexpr (kSM80CpAsyncUseL2Hint) {
        cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
            *reinterpret_cast<const cute::uint128_t*>(gmem_src),
            *reinterpret_cast<cute::uint128_t*>(smem_dst),
            pred);
    } else {
        cp_async_cg_zfill_16_no_hint(smem_dst, gmem_src, pred);
    }
}

CUTLASS_DEVICE void
st_global_cs(void* ptr, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

CUTLASS_DEVICE uint32_t
pack_s8x4(const int a, const int b, const int c, const int d) {
    uint32_t packed;
    asm("{ .reg .b32 high; "
        "cvt.pack.sat.s8.s32.b32 high, %4, %3, 0; "
        "cvt.pack.sat.s8.s32.b32 %0, %2, %1, high; }"
        : "=r"(packed) : "r"(a), "r"(b), "r"(c), "r"(d));
    return packed;
}

}  // namespace deep_gemm::ptx
#endif
