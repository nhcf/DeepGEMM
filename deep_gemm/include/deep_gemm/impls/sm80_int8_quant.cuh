// SM80 per-token symmetric INT8 activation quantization and fused SiLU*Up + Quant kernels.
// Preserves bit-exact BF16 rounding boundaries between MoE gate_up and down projections.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include <deep_gemm/common/compile.cuh>
#include <deep_gemm/ptx/sm80.cuh>

namespace deep_gemm::sm80 {

constexpr int kQuantVectorSize = 8;
constexpr unsigned int kFullWarpMask = 0xffffffffu;

CUTLASS_DEVICE float load_bf16(const unsigned int pair, const int half) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(pair >> (16 * half))));
}

CUTLASS_DEVICE float warp_absmax(const float value) {
    return __uint_as_float(__reduce_max_sync(kFullWarpMask, __float_as_uint(value)));
}

CUTLASS_DEVICE float quant_amax(const float maximum) {
    return fmaxf(maximum, 1e-10f);
}

// Symmetric INT8 quantization with IEEE round-half-away-from-zero (`rz` after +/- 0.5 bias).
// Why `__fadd_rz` + `__float2int_rz` instead of `__float2int_rn` or `__fadd_rn`:
//   - `__float2int_rn` rounds half-integers toward EVEN (0.5 -> 0), diverging from standard
//     per-token quantization (`round(x / scale)`).
//   - Using `__fadd_rn(scaled, +-0.5f)` would round e.g. `0.49999997f + 0.5f` up to `1.0f`
//     and inflate ties by 1 ULP; round-toward-zero (`__fadd_rz`) keeps values strictly < 0.5
//     below 1.0 before `__float2int_rz` truncation, while exact `.5` hits `1.0` cleanly.
//   - Assumes caller passes `inverse_scale = 127.0f / amax` so `|scaled| <= 127.0f` (fits int8).
CUTLASS_DEVICE int quant_value(const float value, const float inverse_scale) {
    const float scaled = __fmul_rn(value, inverse_scale);
    // NOTES: RZ on the half-unit addition preserves values just below a tie.
    const float half = copysignf(0.5f, scaled);
    return __float2int_rz(__fadd_rz(scaled, half));
}

// Dynamic symmetric per-token BF16 -> INT8 quantization (1 CTA = 256 threads per token row).
//
// Key techniques:
//   1. Vectorized 16B `uint4` loads (8 BF16 elements/vector) cached directly in `packed[]` regs.
//   2. Bitwise BF16 absmax: IEEE/BF16 magnitude bits (bits 14..0, mask `0x7fffu`) are strictly
//      monotonic for non-negative numbers. Integer `__reduce_max_sync` computes exact warp max
//      on raw uint16 halves without casting every element to FP32 first, then shifts `<< 16`
//      to reconstruct the single winning FP32 `amax` (zero-padded low 16 bits match BF16).
//   3. Optional fused MoE scatter (`kWithScatter == true`): quantizes each row once in registers
//      and writes identical int8 vectors + `row_scale` directly to all `top_k` `scatter[row, :]`
//      expert slots, avoiding intermediate HBM traffic.
template <bool kWithScatter, int kNumVectorsPerThread>
CUTLASS_GLOBAL __launch_bounds__(256, 1) void
sm80_per_token_quant_int8_impl(const uint4* __restrict__ input, uint2* __restrict__ output,
                               float* __restrict__ scales, const int* __restrict__ scatter,
                               const int columns, const int output_rows, const int top_k) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    constexpr int kNumThreads = 256;
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int vectors = columns / kQuantVectorSize;
    const auto* input_row = input + int64_t(row) * vectors;
    uint4 packed[kNumVectorsPerThread];
    // Exploit IEEE/BF16 monotonic bit order on non-negative values: masking sign bit (0x7fff)
    // allows integer `__reduce_max_sync` directly on raw 16-bit BF16 representations.
    unsigned int maximum = 0;
    #pragma unroll
    for (int i = 0; i < kNumVectorsPerThread; ++ i) {
        const int column = lane + i * kNumThreads;
        if (column < vectors) {
            packed[i] = input_row[column];
            const unsigned int parts[] = {packed[i].x, packed[i].y, packed[i].z, packed[i].w};
            #pragma unroll
            for (int part = 0; part < 4; ++ part) {
                const unsigned int pair = parts[part];
                maximum = max(maximum, max(pair & 0x7fffu, pair >> 16 & 0x7fffu));
            }
        }
    }

    __shared__ unsigned int warp_maxima[kNumThreads / 32];
    maximum = __reduce_max_sync(kFullWarpMask, maximum);
    const int warp_lane = lane & 31;
    if (warp_lane == 0)
        warp_maxima[lane / 32] = maximum;
    __syncthreads();
    maximum = __reduce_max_sync(kFullWarpMask, warp_lane < kNumThreads / 32 ? warp_maxima[warp_lane] : 0);
    const float amax = quant_amax(__uint_as_float(maximum << 16));
    const float row_scale = amax * (1.0f / 127.0f);
    const float row_inverse_scale = __fdividef(127.0f, amax);

    uint2 quantized[kNumVectorsPerThread];
    #pragma unroll
    for (int i = 0; i < kNumVectorsPerThread; ++ i) {
        if (lane + i * kNumThreads < vectors) {
            const unsigned int parts[] = {packed[i].x, packed[i].y, packed[i].z, packed[i].w};
            unsigned int dst[2];
            #pragma unroll
            for (int part = 0; part < 2; ++ part) {
                const unsigned int lo = parts[part * 2], hi = parts[part * 2 + 1];
                dst[part] = ptx::pack_s8x4(quant_value(load_bf16(lo, 0), row_inverse_scale),
                                           quant_value(load_bf16(lo, 1), row_inverse_scale),
                                           quant_value(load_bf16(hi, 0), row_inverse_scale),
                                           quant_value(load_bf16(hi, 1), row_inverse_scale));
            }
            quantized[i] = make_uint2(dst[0], dst[1]);
        }
    }

    const int copies = kWithScatter ? top_k : 1;
    for (int copy = 0; copy < copies; ++ copy) {
        const int dst = kWithScatter ? scatter[int64_t(row) * top_k + copy] : row;
        if (dst < 0 or dst >= output_rows)
            continue;
        auto* output_row = output + int64_t(dst) * vectors;
        #pragma unroll
        for (int i = 0; i < kNumVectorsPerThread; ++ i) {
            const int column = lane + i * kNumThreads;
            if (column < vectors)
                output_row[column] = quantized[i];
        }
        if (lane == 0)
            scales[dst] = row_scale;
    }
#endif
}

// Fused `SiLU(gate) * up` + dynamic per-token INT8 quantization (`1 warp` per token row).
// Eliminates writing and re-reading the intermediate `[rows, I]` BF16 activation tensor in HBM.
// Supported up to K <= 256 vectors/row (`32 lanes * 8 elems/lane = 256` cols/warp pass).
template <int kNumWarps, bool kWithValidRows>
CUTLASS_GLOBAL __launch_bounds__(kNumWarps * 32, 1) void
sm80_silu_and_mul_quant_int8_impl(const uint4* __restrict__ input, uint2* __restrict__ output,
                                  float* __restrict__ scales, const int* __restrict__ valid_rows,
                                  const int rows, const int columns) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 800)) or defined(__CLION_IDE__)
    const int row = static_cast<int>(blockIdx.x) * kNumWarps + (static_cast<int>(threadIdx.x) >> 5);
    if (row >= rows or (kWithValidRows and row >= *valid_rows))
        return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int vectors = columns / kQuantVectorSize;
    float activated[kQuantVectorSize];
    float maximum = 0;
    if (lane < vectors) {
        const uint4 gate = input[int64_t(row) * 2 * vectors + lane];
        const uint4 up = input[int64_t(row) * 2 * vectors + vectors + lane];
        const unsigned int gates[] = {gate.x, gate.y, gate.z, gate.w};
        const unsigned int ups[] = {up.x, up.y, up.z, up.w};
        #pragma unroll
        for (int i = 0; i < kQuantVectorSize; ++ i) {
            const float g = load_bf16(gates[i / 2], i % 2);
            const float u = load_bf16(ups[i / 2], i % 2);
            const float silu = __fdividef(g, 1.0f + __expf(-g));
            // Bit-exact numerical equivalence invariant (`max_abs == 0.0` vs two-stage kernel):
            //   Unfused execution stores `BF16(silu(g) * u)` to HBM before quantization reads it back,
            //   truncating 23 mantissa bits down to 7 bits. If the fused kernel quantized `silu * u`
            //   directly in FP32, edge values near `.5 * scale` ties could round to +-1 different INT8
            //   integers. Performing explicit FP32 -> BF16 -> FP32 round-trip in registers guarantees
            //   0-ULP parity with unfused BF16 storage at near-zero ALU cost.
            activated[i] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(silu, u)));
            maximum = fmaxf(maximum, fabsf(activated[i]));
        }
    }
    const float amax = quant_amax(warp_absmax(maximum));
    const float inverse_scale = __fdividef(127.0f, amax);
    if (lane < vectors) {
        const unsigned int lo = ptx::pack_s8x4(quant_value(activated[0], inverse_scale),
                                               quant_value(activated[1], inverse_scale),
                                               quant_value(activated[2], inverse_scale),
                                               quant_value(activated[3], inverse_scale));
        const unsigned int hi = ptx::pack_s8x4(quant_value(activated[4], inverse_scale),
                                               quant_value(activated[5], inverse_scale),
                                               quant_value(activated[6], inverse_scale),
                                               quant_value(activated[7], inverse_scale));
        output[int64_t(row) * vectors + lane] = make_uint2(lo, hi);
    }
    if (lane == 0)
        scales[row] = amax * (1.0f / 127.0f);
#endif
}

}  // namespace deep_gemm::sm80
