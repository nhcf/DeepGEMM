#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>

#include "../jit_kernels/impls/sm80_m_grouped_int8_gemm.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::gemm {

using Int8WithScale = std::pair<torch::Tensor, torch::Tensor>;

static void run_sm80_grouped_int8(const Int8WithScale& lhs, const Int8WithScale& rhs,
                                 const torch::Tensor& out, const torch::Tensor& metadata,
                                 const sm80::Layout layout) {
    const auto& [a, sa] = lhs;
    const auto& [b, sb] = rhs;
    DG_HOST_ASSERT(layout == sm80::Labeled);
    DG_HOST_ASSERT(a.is_cuda());
    DG_HOST_ASSERT(a.dim() == 2 && b.dim() == 3);
    const auto experts = b.size(0), n = b.size(1), k = b.size(2);
    const auto m = a.size(-2);
    DG_HOST_ASSERT(experts > 0 && experts <= 4096 && n > 0 && n <= 65535 * 32 && k > 0 && k <= 131071);
    DG_HOST_ASSERT(m <= INT32_MAX - 64 && a.size(-1) == k);

    const auto check = [&](const torch::Tensor& tensor, const torch::ScalarType dtype) {
        DG_HOST_ASSERT(tensor.device() == a.device() && tensor.scalar_type() == dtype && tensor.is_contiguous());
    };
    const auto check_scale = [&](const torch::Tensor& scale, const c10::IntArrayRef leading) {
        check(scale, torch::kFloat32);
        DG_HOST_ASSERT(scale.sizes() == leading ||
                       (scale.dim() == int64_t(leading.size()) + 1 && scale.size(-1) == 1 &&
                        scale.sizes().slice(0, leading.size()) == leading));
    };
    check(a, torch::kInt8);
    check(b, torch::kInt8);
    check(out, torch::kBFloat16);
    check(metadata, torch::kInt32);
    DG_HOST_ASSERT(metadata.dim() == 1 && metadata.size(0) == m);
    const auto leading = a.sizes().slice(0, a.dim() - 1);
    DG_HOST_ASSERT(out.dim() == a.dim() && out.size(-1) == n &&
                   out.sizes().slice(0, out.dim() - 1) == leading);
    check_scale(sa, leading);
    check_scale(sb, b.sizes().slice(0, 2));

    const c10::cuda::CUDAGuard guard(a.device());
    const auto prop = at::cuda::getDeviceProperties(a.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 0 && "SM80 INT8 grouped GEMM requires compute capability 8.0");
    if (m == 0)
        return;

    const auto desc = GemmDesc {
        .gemm_type = GemmType::MGroupedContiguous,
        .kernel_type = KernelType::Kernel1D1D,
        .m = int(m), .n = int(n), .k = int(k), .num_groups = int(experts),
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(), .cd_dtype = out.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = prop->multiProcessorCount, .tc_util = 100, .compiled_dims = "",
        .ensure_zero_padding = false,
        .expected_m = 0,
    };
    const auto problem = sm80::Problem {
        .a = a.data_ptr<int8_t>(), .as = sa.data_ptr<float>(),
        .b = b.data_ptr<int8_t>(), .bs = sb.data_ptr<float>(),
        .out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        .metadata = metadata.data_ptr<int>(), .plan = nullptr,
        .m = desc.m, .n = desc.n, .k = desc.k, .experts = desc.num_groups,
        .routed_out = nullptr, .route_slots = nullptr, .route_weights = nullptr,
    };
    SM80MGroupedInt8GemmRuntime::compile_and_launch(desc, layout, problem, a.device());
}

static void m_grouped_gemm_int8_int8_bf16_nt_nopad(
    const std::pair<torch::Tensor, torch::Tensor>& lhs,
    const std::pair<torch::Tensor, torch::Tensor>& rhs,
    const torch::Tensor& out, const std::optional<torch::Tensor>& m_indices) {
    DG_HOST_ASSERT(m_indices.has_value() && "a row label is required");
    run_sm80_grouped_int8(lhs, rhs, out, *m_indices, sm80::Labeled);
}

static void register_sm80_grouped_int8_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("m_grouped_gemm_int8_int8_bf16_nt_nopad", &m_grouped_gemm_int8_int8_bf16_nt_nopad,
          py::arg("lhs"), py::arg("rhs"), py::arg("out"), py::arg("m_indices"));
}

}  // namespace deep_gemm::gemm
