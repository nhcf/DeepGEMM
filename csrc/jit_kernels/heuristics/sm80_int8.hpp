#pragma once

#include <cstdint>

#include <deep_gemm/common/sm80_grouped_int8.cuh>

#include "config.hpp"

namespace deep_gemm {

enum class SM80Int8KernelKind : int {
    Grouped = 0,
};

struct SM80Int8Config {
    SM80Int8KernelKind kind = SM80Int8KernelKind::Grouped;
    int row_groups = 1;
    int warps = 4;
    int block_k = 0;
    bool aligned = false;

    int block_m() const {
        return row_groups * 8;
    }

    int block_n() const {
        return warps * 16;
    }

    int num_threads() const {
        return warps * 32;
    }
};

static SM80Int8Config get_sm80_int8_config(const GemmDesc& desc, const sm80::Layout layout,
                                           const sm80::Problem& problem) {
    const auto ab = reinterpret_cast<uintptr_t>(problem.a) | reinterpret_cast<uintptr_t>(problem.b);
    const bool aligned = desc.k % 32 == 0 && (ab & 3) == 0;
    const bool vector_aligned = aligned && (ab & 15) == 0;
    if (layout != sm80::Masked)
        return {SM80Int8KernelKind::Grouped, 1, 4, 0, aligned};

    const int rows = desc.expected_m;
    const int row_groups = rows > 8 ? 2 : 1;
    const bool staged = vector_aligned && desc.k >= 128;
    const int block_k = staged ? (desc.k >= 1024 ? 128 : 64) : 0;
    return {SM80Int8KernelKind::Grouped, row_groups, 4, block_k, aligned};
}

}  // namespace deep_gemm
