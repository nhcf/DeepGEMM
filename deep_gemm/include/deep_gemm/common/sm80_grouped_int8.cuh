// Shared host/device problem descriptor and grouping layouts for SM80 INT8 grouped GEMM.
#pragma once

#include <cstdint>
#include <cuda_bf16.h>

#include <deep_gemm/common/compile.cuh>

namespace deep_gemm::sm80 {

template <typename T>
CUTLASS_HOST_DEVICE constexpr T ceil_div(const T a, const T b) {
    return (a + b - 1) / b;
}

// Grouping layout modes supported by the SM80 INT8 grouped GEMM kernels:
// - Compact:    tightly packed rows by expert (`metadata[E]` holds per-expert row counts, zero padding)
// - Labeled:    one row per CTA (`metadata[m]` gives expert id; arbitrary/no padding)
// - Contiguous: one row per CTA (`metadata[m]` gives expert id; invalid slots zeroed in `out`)
// - Masked:     3D padded `[E, M, K]` tensor (`metadata[E]` gives valid rows per expert; CUDA-Graph friendly)
enum Layout : int {
    Compact     = 0,
    Labeled     = 1,
    Contiguous  = 2,
    Masked      = 3,
};

// Device-side descriptor passed by value to SM80 grouped INT8 kernels and tile schedulers.
struct Problem {
    const int8_t* a;          // Quantized activations: [M, K] (or [B_tokens, K] when GatherA is active)
    const float* as;          // Per-token activation scales (FP32)
    const int8_t* b;          // Expert weights [E, N, K] (row-major K-contiguous)
    const float* bs;          // Per-expert per-channel weight scales [E, N] (FP32)
    __nv_bfloat16* out;       // BF16 output [M, N] (null when fused routed output is enabled)
    const int* metadata;      // Per-expert counts (Compact/Masked) or per-row expert ids (Labeled/Contiguous)
    int* plan;                // Optional precomputed [3, E] tile plan buffer (begin, end, tile_end)
    int m, n, k, experts;     // Total active/logical rows, output width N, reduction dim K, expert count E
    float* routed_out;        // Optional FP32 route-major output buffer for fused routed epilogue
    const int* route_slots;   // In fused routed mode: dst route slot; in GatherA mode: src token index for `a`/`as`
    const float* route_weights; // Optional Top-K routing weights multiplied before writing `routed_out`
};

}  // namespace deep_gemm::sm80
