#pragma once

#include <cstdint>
#include <cuda_bf16.h>

#include <deep_gemm/common/compile.cuh>

namespace deep_gemm::sm80 {

template <typename T>
CUTLASS_HOST_DEVICE constexpr T ceil_div(const T a, const T b) {
    return (a + b - 1) / b;
}

enum Layout : int {
    Compact     = 0,
    Labeled     = 1,
    Contiguous  = 2,
    Masked      = 3,
};

struct Problem {
    const int8_t* a;
    const float* as;
    const int8_t* b;
    const float* bs;
    __nv_bfloat16* out;
    const int* metadata;
    int* plan;
    int m, n, k, experts;
    float* routed_out;
    const int* route_slots;
    const float* route_weights;
};

}  // namespace deep_gemm::sm80
