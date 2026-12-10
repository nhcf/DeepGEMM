#pragma once

#include <cstdint>

#include <deep_gemm/common/sm80_grouped_int8.cuh>

#include "config.hpp"

namespace deep_gemm {

enum class SM80Int8KernelKind : int {
    Grouped = 0,
    ShortK = 1,
    ShortKNarrow = 2,
};

struct SM80Int8Config {
    SM80Int8KernelKind kind = SM80Int8KernelKind::Grouped;
    int row_groups = 1;
    int warps = 4;
    int block_k = 0;
    int stages = 0;
    bool aligned = false;
    bool inline_plan = false;

    int block_m() const {
        return kind == SM80Int8KernelKind::ShortK ? 64 : row_groups * 8;
    }

    int block_n() const {
        return kind == SM80Int8KernelKind::ShortK ? 128 : warps * 16;
    }

    int num_threads() const {
        return kind == SM80Int8KernelKind::ShortK ? 256 : warps * 32;
    }
};

static SM80Int8Config get_sm80_int8_config(const GemmDesc& desc, const sm80::Layout layout,
                                           const sm80::Problem& problem) {
    const auto ab = reinterpret_cast<uintptr_t>(problem.a) | reinterpret_cast<uintptr_t>(problem.b);
    const bool aligned = desc.k % 32 == 0 && (ab & 3) == 0;
    const bool vector_aligned = aligned && (ab & 15) == 0;
    const bool compact = layout == sm80::Compact;
    const bool masked = layout == sm80::Masked;
    if (!compact && !masked)
        return {SM80Int8KernelKind::Grouped, 1, 4, 0, 0, aligned, false};

    const int rows = masked ? desc.expected_m : 1 + (desc.m - 1) / desc.num_groups;
    const int row_groups = compact && rows >= 96 ? 8 :
                           compact && rows > 64 ? 4 : rows > 8 ? 2 : 1;
    const int warps = row_groups == 8 ? 8 : compact && row_groups == 1 && desc.k >= 1024 ? 2 : 4;
    const bool staged = vector_aligned && desc.k >= 128;
    const int block_k = staged ? (row_groups < 8 && desc.k >= 1024 ? 128 : 64) : 0;
    const bool inline_plan = compact && row_groups == 1 && staged &&
                             desc.m <= 256 && desc.num_groups <= 256;
    const bool short_k = compact && row_groups >= 2 && vector_aligned &&
                         desc.k <= 192 && desc.k % 64 == 0 && desc.n % 8 == 0 &&
                         (reinterpret_cast<uintptr_t>(problem.bs) & 7) == 0 &&
                         (reinterpret_cast<uintptr_t>(problem.out) & 15) == 0 &&
                         problem.routed_out == nullptr;
    if (short_k)
        return {SM80Int8KernelKind::ShortK, 8, 8, 64, 3, aligned, false};
    return {SM80Int8KernelKind::Grouped, row_groups, warps, block_k, 0, aligned, inline_plan};
}

}  // namespace deep_gemm
