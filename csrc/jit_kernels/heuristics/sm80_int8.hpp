// Shape-bucketed O(1) LUT registry, validation rules, and heuristic fallback
// for dispatching SM80 W8A8-INT8 grouped GEMM microkernels.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include <deep_gemm/common/sm80_grouped_int8.cuh>

#include "../../utils/exception.hpp"
#include "config.hpp"

namespace deep_gemm {

// Kernel specialization families dispatched by `SM80MGroupedInt8GemmRuntime`.
enum class SM80Int8KernelKind : int {
    Grouped = 0,       // General 3-stage or un-staged kernel (all 4 layouts, optional InlinePlan/routed)
    ShortK = 1,        // 64x128 8-warp short-K kernel with swizzled BF16 epilogue (K <= 192)
    ShortKNarrow = 2,  // Single-barrier narrow decode down-proj kernel (BlockM in {8, 16})
    Prefill = 3,       // 8-warp dynamic-SMEM prefill kernel (2D L2 swizzle + GatherA)
};

// Runtime kernel configuration selected via LUT lookup, explicit override, or heuristics.
struct SM80Int8Config {
    SM80Int8KernelKind kind = SM80Int8KernelKind::Grouped;
    int row_groups = 1;       // BlockM = row_groups * 8 (for Grouped/ShortKNarrow/Prefill)
    int warps = 4;            // BlockN = warps * 16 (for Grouped/ShortKNarrow/Prefill)
    int block_k = 0;          // 0 = direct global loads; 64/128 = SMEM staged cp.async pipeline
    int stages = 0;           // Explicit SMEM pipeline stages (used by ShortKNarrow/ShortK/Prefill)
    bool aligned = false;     // True if pointers & K satisfy 4-byte/32-element alignment
    bool inline_plan = false; // Fuse compact tile plan inside GEMM CTA via SMEM BlockScan
    bool swizzle = true;      // Enable 2D L2 CTA swizzle (Prefill kernel)

    int block_m() const {
        return kind == SM80Int8KernelKind::ShortK ? 64 : row_groups * 8;
    }

    int block_n() const {
        return kind == SM80Int8KernelKind::ShortK ? 128 : warps * 16;
    }

    int num_threads() const {
        return (kind == SM80Int8KernelKind::ShortK || kind == SM80Int8KernelKind::Prefill) ? 256 : warps * 32;
    }

    // Verify hardware constraints (alignment, shared memory budget, InlinePlan/GatherA/routed invariants).
    bool is_valid_for(const GemmDesc& desc, const sm80::Layout layout,
                      const sm80::Problem& problem) const {
        const auto ab = reinterpret_cast<uintptr_t>(problem.a) | reinterpret_cast<uintptr_t>(problem.b);
        const bool k_aligned = desc.k % 32 == 0 && (ab & 3) == 0;
        const bool vector_aligned = k_aligned && (ab & 15) == 0;
        const bool compact = layout == sm80::Compact;
        const bool routed = problem.routed_out != nullptr;
        const bool gather_a = !routed && problem.route_slots != nullptr;
        if (gather_a && kind != SM80Int8KernelKind::Prefill)
            return false;

        if (inline_plan) {
            const int threads = num_threads();
            if (!compact || desc.num_groups > 256 || threads <= 0 || threads > 256 || (256 % threads) != 0)
                return false;
        }

        if (kind == SM80Int8KernelKind::Grouped) {
            if (row_groups != 1 && row_groups != 2 && row_groups != 4 && row_groups != 8)
                return false;
            if (warps != 2 && warps != 4 && warps != 8)
                return false;
            if (block_k != 0 && block_k != 64 && block_k != 128)
                return false;
            if (block_k > 0) {
                if (!vector_aligned || desc.k < block_k)
                    return false;
                const int smem_bytes = 3 * (row_groups * 8 + warps * 16) * block_k + (inline_plan ? 1024 : 0);
                if (smem_bytes > 48 * 1024)
                    return false;
            }
            return true;
        }

        if (kind == SM80Int8KernelKind::ShortK) {
            return compact && !routed && vector_aligned &&
                   desc.k <= 192 && desc.k % 64 == 0 && desc.n % 8 == 0 &&
                   (reinterpret_cast<uintptr_t>(problem.bs) & 7) == 0 &&
                   (reinterpret_cast<uintptr_t>(problem.out) & 15) == 0;
        }

        if (kind == SM80Int8KernelKind::ShortKNarrow) {
            if (!compact || !vector_aligned)
                return false;
            if (row_groups != 1 && row_groups != 2)
                return false;
            if (warps != 4 && warps != 8)
                return false;
            const int req_stages = (desc.k + 63) / 64;
            if (stages < 1 || stages > 4 || stages < req_stages)
                return false;
            const int smem_bytes = stages * (row_groups * 8 + warps * 16) * 64;
            return smem_bytes <= 48 * 1024;
        }

        if (kind == SM80Int8KernelKind::Prefill) {
            if (!compact || routed || inline_plan || !vector_aligned)
                return false;
            if ((block_k != 64 && block_k != 128) || (stages != 3 && stages != 4))
                return false;
            if (desc.k < block_k || desc.k % block_k != 0 || desc.n % 8 != 0)
                return false;
            if ((reinterpret_cast<uintptr_t>(problem.bs) & 7) != 0 ||
                (reinterpret_cast<uintptr_t>(problem.out) & 15) != 0)
                return false;
            if (row_groups != 8 && row_groups != 16)
                return false;
            if (warps != 4 && warps != 8 && !(warps == 16 && row_groups == 8))
                return false;
            const int smem_bytes = stages * (row_groups * 8 + warps * 16) * block_k;
            const int out_smem_bytes = (row_groups * 8) * (warps * 16) * 2;
            return smem_bytes <= 160 * 1024 && smem_bytes >= out_smem_bytes;
        }

        return false;
    }
};

// Shape bucket key `(layout, E, N, K)` for O(1) runtime LUT lookup.
struct SM80Int8LutKey {
    int layout;
    int num_groups;
    int n;
    int k;

    bool operator==(const SM80Int8LutKey& other) const {
        return layout == other.layout && num_groups == other.num_groups && n == other.n && k == other.k;
    }
};

struct SM80Int8LutKeyHash {
    size_t operator()(const SM80Int8LutKey& key) const {
        size_t h = std::hash<int>{}(key.layout);
        h ^= std::hash<int>{}(key.num_groups) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(key.n) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(key.k) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

// Bucket entry sorted in ascending order of `m_max` (`<= 0` represents +inf fallback).
struct SM80Int8LutEntry {
    int m_max;  // <= 0 means unbounded
    SM80Int8Config config;
};

namespace detail {
inline std::mutex& sm80_lut_mutex() {
    static std::mutex mtx;
    return mtx;
}

inline std::unordered_map<SM80Int8LutKey, std::vector<SM80Int8LutEntry>, SM80Int8LutKeyHash>& sm80_lut_map() {
    static std::unordered_map<SM80Int8LutKey, std::vector<SM80Int8LutEntry>, SM80Int8LutKeyHash> map;
    return map;
}
}  // namespace detail

inline void clear_sm80_int8_lut() {
    std::lock_guard<std::mutex> lock(detail::sm80_lut_mutex());
    detail::sm80_lut_map().clear();
}

// Upsert a bucket entry `(layout, num_groups, n, k, m_max)` and maintain ascending `m_max` order.
inline void set_sm80_int8_lut_entry(const int layout, const int num_groups, const int n, const int k,
                                    const int m_max, const SM80Int8Config& cfg) {
    std::lock_guard<std::mutex> lock(detail::sm80_lut_mutex());
    const SM80Int8LutKey key{layout, num_groups, n, k};
    auto& entries = detail::sm80_lut_map()[key];
    bool replaced = false;
    for (auto& e : entries) {
        if (e.m_max == m_max) {
            e.config = cfg;
            replaced = true;
            break;
        }
    }
    if (!replaced)
        entries.push_back({m_max, cfg});
    std::sort(entries.begin(), entries.end(), [](const SM80Int8LutEntry& a, const SM80Int8LutEntry& b) {
        const int ma = a.m_max <= 0 ? INT_MAX : a.m_max;
        const int mb = b.m_max <= 0 ? INT_MAX : b.m_max;
        return ma < mb;
    });
}

inline std::vector<std::pair<SM80Int8LutKey, std::vector<SM80Int8LutEntry>>> get_sm80_int8_lut_entries() {
    std::lock_guard<std::mutex> lock(detail::sm80_lut_mutex());
    std::vector<std::pair<SM80Int8LutKey, std::vector<SM80Int8LutEntry>>> out;
    const auto& map = detail::sm80_lut_map();
    out.reserve(map.size());
    for (const auto& kv : map)
        out.push_back(kv);
    return out;
}

// Deterministic fallback heuristic when a shape misses the JSON LUT or fails LUT validation.
static SM80Int8Config get_sm80_int8_heuristic_config(const GemmDesc& desc, const sm80::Layout layout,
                                                     const sm80::Problem& problem) {
    const auto ab = reinterpret_cast<uintptr_t>(problem.a) | reinterpret_cast<uintptr_t>(problem.b);
    const bool aligned = desc.k % 32 == 0 && (ab & 3) == 0;
    const bool vector_aligned = aligned && (ab & 15) == 0;
    const bool compact = layout == sm80::Compact;
    const bool masked = layout == sm80::Masked;
    if (!compact && !masked)
        return {SM80Int8KernelKind::Grouped, 1, 4, 0, 0, aligned, false};
    if (problem.routed_out == nullptr && problem.route_slots != nullptr) {
        const int bk = (desc.k >= 128 && desc.k % 128 == 0) ? 128 : 64;
        return {SM80Int8KernelKind::Prefill, 8, 8, bk, 3, aligned, false, true};
    }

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

// Config resolution order: explicit Python `configs` override -> LUT `(layout, E, N, K, m_max)` -> heuristic.
static SM80Int8Config get_sm80_int8_config(const GemmDesc& desc, const sm80::Layout layout,
                                           const sm80::Problem& problem,
                                           const std::optional<SM80Int8Config>& override_cfg = std::nullopt) {
    const auto ab = reinterpret_cast<uintptr_t>(problem.a) | reinterpret_cast<uintptr_t>(problem.b);
    const bool k_aligned = desc.k % 32 == 0 && (ab & 3) == 0;

    if (override_cfg.has_value()) {
        SM80Int8Config cfg = *override_cfg;
        cfg.aligned = k_aligned;
        DG_HOST_ASSERT(cfg.is_valid_for(desc, layout, problem) && "Invalid SM80 INT8 override config for problem");
        return cfg;
    }

    {
        std::lock_guard<std::mutex> lock(detail::sm80_lut_mutex());
        const auto& map = detail::sm80_lut_map();
        const SM80Int8LutKey key{static_cast<int>(layout), desc.num_groups, desc.n, desc.k};
        const auto it = map.find(key);
        if (it != map.end()) {
            for (const auto& entry : it->second) {
                if (entry.m_max <= 0 || desc.m <= entry.m_max) {
                    SM80Int8Config cfg = entry.config;
                    cfg.aligned = k_aligned;
                    if (cfg.is_valid_for(desc, layout, problem))
                        return cfg;
                    break;
                }
            }
        }
    }

    return get_sm80_int8_heuristic_config(desc, layout, problem);
}

}  // namespace deep_gemm
