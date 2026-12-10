#pragma once

#include <format>

#include "../../runtime/jit.hpp"

namespace deep_gemm::sm80 {

class Int8QuantRuntime final {
public:
    static auto compile(const std::string& name, const std::string& specialization) {
        return jit->compile(name, std::format(R"(
#include <deep_gemm/impls/sm80_int8_quant.cuh>

using namespace deep_gemm::sm80;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&{});
}}
)", specialization), {.arch = "80"});
    }

    static void per_token(const void* input, void* output, float* scale, const int* scatter,
                          int rows, int columns, int output_rows, int top_k) {
        constexpr int Threads = 256;
        const int vectors_per_thread = (columns + Threads * 8 - 1) / (Threads * 8);
        const auto kernel = compile("sm80_per_token_quant_int8",
                                    std::format("sm80_per_token_quant_int8_impl<{}, {}>",
                                                scatter != nullptr, vectors_per_thread));
        jit->launch(kernel, {.grid_dim = dim3(rows), .block_dim = dim3(Threads)},
                    input, output, scale, scatter, columns, output_rows, top_k);
    }

    static void silu_and_mul(const void* input, void* output, float* scale,
                             const int* valid_rows, int rows, int columns) {
        const int warps = rows < 128 ? 1 : 4;
        const auto kernel = compile("sm80_silu_and_mul_quant_int8",
                                    std::format("sm80_silu_and_mul_quant_int8_impl<{}, {}>",
                                                warps, valid_rows != nullptr));
        jit->launch(kernel, {.grid_dim = dim3((rows + warps - 1) / warps), .block_dim = dim3(warps * 32)},
                    input, output, scale, valid_rows, rows, columns);
    }
};

}  // namespace deep_gemm::sm80
