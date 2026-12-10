#pragma once

#include <format>
#include <torch/python.h>

#include "../../runtime/jit.hpp"
#include "../heuristics/sm80_int8.hpp"

namespace deep_gemm {

class SM80MGroupedInt8GemmRuntime final {
public:
    static void compile_and_launch(const GemmDesc& desc, const sm80::Layout layout,
                                   sm80::Problem problem, const torch::Device& device) {
        (void)device;
        const auto config = get_sm80_int8_config(desc, layout, problem);
        const bool masked = layout == sm80::Masked;
        const int block_m = config.block_m();
        const int block_n = config.block_n();
        const int m_tiles = masked ? ceil_div(desc.m, block_m) : desc.m;
        const auto launch_options = deep_jit::cuda::LaunchOptions {
            .grid_dim = dim3(m_tiles, ceil_div(desc.n, block_n), masked ? desc.num_groups : 1),
            .block_dim = dim3(config.num_threads(), 1, 1),
        };
        const auto kernel = compile("sm80_m_grouped_int8_gemm",
                                    std::format("sm80_m_grouped_int8_gemm_impl<static_cast<Layout>({}), {}, {}, {}, {}>",
                                                static_cast<int>(layout), config.row_groups, config.warps,
                                                config.aligned, config.block_k));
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
