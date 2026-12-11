// Pybind11 C++ APIs for SM80 per-token INT8 quantization and fused SiLU*Up+Quant kernels.
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include "../jit_kernels/impls/sm80_int8_quant.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::quantization {

static void check_int8_quant_buffers(const torch::Tensor& input, const torch::Tensor& output,
                                    const torch::Tensor& scales) {
    DG_HOST_ASSERT(input.is_cuda() && input.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(input.dim() == 2 && output.dim() == 2 && input.is_contiguous() && output.is_contiguous());
    DG_HOST_ASSERT(output.device() == input.device() && output.scalar_type() == torch::kInt8);
    DG_HOST_ASSERT(scales.device() == input.device() && scales.scalar_type() == torch::kFloat32 && scales.is_contiguous());
    DG_HOST_ASSERT((scales.dim() == 1 || (scales.dim() == 2 && scales.size(1) == 1)) &&
                   scales.size(0) == output.size(0));
    DG_HOST_ASSERT(input.size(0) < INT32_MAX - 4 && output.size(0) < INT32_MAX);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(output.data_ptr()) % 8 == 0);
    const auto prop = at::cuda::getDeviceProperties(input.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 0);
}

// Quantize BF16 `[rows, cols]` to INT8 `[output_rows, cols]` + FP32 scales, optionally scattering via `scatter_indices`.
static void per_token_quant_int8(const torch::Tensor& input, const torch::Tensor& output,
                                 const torch::Tensor& scales,
                                 const std::optional<torch::Tensor>& scatter_indices) {
    check_int8_quant_buffers(input, output, scales);
    const auto rows = input.size(0), columns = input.size(1);
    DG_HOST_ASSERT(columns > 0 && columns <= 8192 && columns % 8 == 0 && output.size(1) == columns);
    int top_k = 1;
    const int* scatter = nullptr;
    if (scatter_indices) {
        const auto& indices = *scatter_indices;
        DG_HOST_ASSERT(indices.device() == input.device() && indices.scalar_type() == torch::kInt32);
        DG_HOST_ASSERT(indices.dim() == 2 && indices.size(0) == rows && indices.is_contiguous());
        DG_HOST_ASSERT(indices.size(1) > 0 && indices.size(1) <= INT32_MAX);
        top_k = int(indices.size(1));
        scatter = indices.data_ptr<int>();
    } else {
        DG_HOST_ASSERT(output.size(0) == rows);
    }
    if (rows == 0 || output.size(0) == 0)
        return;
    const c10::cuda::CUDAGuard guard(input.device());
    sm80::Int8QuantRuntime::per_token(input.data_ptr(), output.data_ptr(), scales.data_ptr<float>(),
                                     scatter, int(rows), int(columns), int(output.size(0)), top_k);
}

// Compute `silu(gate) * up` on `[rows, 2 * columns]` BF16 input and quantize directly to INT8 `[rows, columns]`.
static void silu_and_mul_quant_int8(const torch::Tensor& input, const torch::Tensor& output,
                                    const torch::Tensor& scales,
                                    const std::optional<torch::Tensor>& valid_rows) {
    check_int8_quant_buffers(input, output, scales);
    const auto rows = input.size(0), columns = output.size(1);
    DG_HOST_ASSERT(columns > 0 && columns <= 256 && columns % 8 == 0);
    DG_HOST_ASSERT(input.size(1) == 2 * columns && output.size(0) == rows);
    const int* valid = nullptr;
    if (valid_rows) {
        const auto& count = *valid_rows;
        DG_HOST_ASSERT(count.device() == input.device() && count.scalar_type() == torch::kInt32);
        DG_HOST_ASSERT(count.numel() == 1 && count.is_contiguous());
        valid = count.data_ptr<int>();
    }
    if (rows == 0)
        return;
    const c10::cuda::CUDAGuard guard(input.device());
    sm80::Int8QuantRuntime::silu_and_mul(input.data_ptr(), output.data_ptr(),
                                        scales.data_ptr<float>(), valid, int(rows), int(columns));
}

static void register_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("per_token_quant_int8", &per_token_quant_int8,
          py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("scatter_indices") = std::nullopt);
    m.def("silu_and_mul_quant_int8", &silu_and_mul_quant_int8,
          py::arg("input"), py::arg("output"), py::arg("scales"), py::arg("valid_rows") = std::nullopt);
}

}  // namespace deep_gemm::quantization
