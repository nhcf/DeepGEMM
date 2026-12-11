// DeepJIT runtime compiler and launcher for SM80 W8A8-INT8 grouped GEMMs.
#pragma once

#include <algorithm>
#include <format>
#include <optional>
#include <torch/python.h>

#include "../../runtime/jit.hpp"
#include "../heuristics/sm80_int8.hpp"

namespace deep_gemm {

class SM80MGroupedInt8GemmRuntime final {
public:
    // Select kernel config, instantiate and cache PTX/cubin for `arch = "80"`, optionally run
    // the 1-CTA `build_plan` kernel when InlinePlan is disabled, and launch the selected GEMM kernel.
    static void compile_and_launch(const GemmDesc& desc, const sm80::Layout layout,
                                   sm80::Problem problem, const torch::Device& device,
                                   const std::optional<SM80Int8Config>& override_cfg = std::nullopt) {
        const auto config = get_sm80_int8_config(desc, layout, problem, override_cfg);
        const bool compact = layout == sm80::Compact;
        const bool masked = layout == sm80::Masked;
        const int active = std::min(desc.m, desc.num_groups);
        const int block_m = config.block_m();
        const int block_n = config.block_n();
        // Upper bound on compact M-tiles when each active expert owns at least one partial tile.
        const int m_tiles = compact ? active + (desc.m - active) / block_m :
                            masked ? ceil_div(desc.m, block_m) : desc.m;
        const auto options = deep_jit::cuda::LaunchOptions {
            .grid_dim = dim3(m_tiles, ceil_div(desc.n, block_n), masked ? desc.num_groups : 1),
            .block_dim = dim3(config.num_threads(), 1, 1),
        };
        const bool routed = problem.routed_out != nullptr;

        auto launch_options = options;
        std::shared_ptr<deep_jit::CUDA::Kernel> kernel;
        if (config.kind == SM80Int8KernelKind::ShortK) {
            DG_HOST_ASSERT(!routed);
            kernel = compile("sm80_m_grouped_int8_short_k_gemm",
                             std::format("sm80_m_grouped_int8_short_k_gemm_impl<{}, {}>", block_m, block_n));
        } else if (config.kind == SM80Int8KernelKind::Prefill) {
            DG_HOST_ASSERT(!routed);
            const bool gather_a = problem.route_slots != nullptr;
            const bool short_k_path = desc.k <= config.stages * config.block_k;
            const int smem_bytes = config.stages * (block_m + block_n) * config.block_k;
            // Prefill kernel opts into dynamic shared memory (>48 KiB) via `num_smem_bytes`.
            launch_options.num_smem_bytes = smem_bytes;
            if (config.swizzle)
                launch_options.grid_dim = dim3(m_tiles * ceil_div(desc.n, block_n), 1, 1);
            kernel = compile("sm80_m_grouped_int8_prefill_gemm",
                             std::format("sm80_m_grouped_int8_prefill_gemm_impl<{}, {}, {}, {}, {}, {}, {}>",
                                         block_m, block_n, config.block_k, config.stages,
                                         short_k_path, config.swizzle, gather_a));
        } else if (config.kind == SM80Int8KernelKind::ShortKNarrow) {
            kernel = compile("sm80_m_grouped_int8_short_k_narrow_gemm",
                             std::format("sm80_m_grouped_int8_short_k_narrow_gemm_impl<{}, {}, {}, {}, {}>",
                                         block_m, block_n, config.stages, config.inline_plan, routed));
        } else {
            kernel = compile("sm80_m_grouped_int8_gemm",
                             std::format("sm80_m_grouped_int8_gemm_impl<static_cast<Layout>({}), {}, {}, {}, {}, {}, {}>",
                                         static_cast<int>(layout), config.row_groups, config.warps,
                                         config.aligned, config.block_k, config.inline_plan, routed));
        }

        torch::Tensor workspace;
        if (compact && !config.inline_plan) {
            const auto plan = compile("sm80_m_grouped_int8_build_plan",
                                      std::format("sm80_m_grouped_int8_build_plan_impl<{}>", block_m));
            workspace = torch::empty({3, desc.num_groups}, torch::TensorOptions().dtype(torch::kInt32).device(device));
            problem.plan = workspace.data_ptr<int>();
            jit->launch(plan, {.grid_dim = dim3(1), .block_dim = dim3(128)}, problem);
        }
        jit->launch(kernel, launch_options, problem);
    }

private:
    static std::shared_ptr<deep_jit::CUDA::Kernel> compile(const char* tag, const std::string& specialization) {
        return jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm80_m_grouped_int8_gemm.cuh>

using namespace deep_gemm::sm80;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{});
}};
)", specialization), {.arch = "80"});
    }
};

}  // namespace deep_gemm
