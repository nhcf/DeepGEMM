// Pybind11 C++ APIs for SM80 MoE route construction (`build_moe_route` for small-batch decode,
// `compact_moe_route` for stripping block-alignment padding).
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include "../runtime/jit.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::moe_route {

// Strip padding from aligned MoE route buckets (`source_tile`) and optionally emit a `target_tile` plan.
static void compact_moe_route(const torch::Tensor& sorted_routes, const torch::Tensor& tile_experts,
                              const torch::Tensor& padded_rows, const torch::Tensor& inverse,
                              const torch::Tensor& route_slots, const torch::Tensor& counts,
                              const int source_tile, const int target_tile,
                              const std::optional<torch::Tensor>& plan) {
    DG_HOST_ASSERT(inverse.is_cuda() && inverse.dim() == 1);
    const auto check = [&](const torch::Tensor& t) {
        DG_HOST_ASSERT(t.device() == inverse.device() && t.scalar_type() == torch::kInt32 &&
                       t.dim() == 1 && t.is_contiguous());
    };
    for (const auto& t : {sorted_routes, tile_experts, padded_rows, inverse, route_slots, counts})
        check(t);
    const auto rows = inverse.numel(), experts = counts.numel();
    DG_HOST_ASSERT(rows > 0 && rows <= 65536 && experts > 0 && experts <= 256 &&
                   padded_rows.numel() == 1 && route_slots.numel() == rows);
    DG_HOST_ASSERT(source_tile > 0 && source_tile <= 256 && target_tile > 0 && target_tile <= 256 &&
                   tile_experts.numel() <= 256 && sorted_routes.numel() <= int64_t(256) * source_tile);
    if (plan) {
        check(*plan);
        const auto active = std::min(rows, experts);
        DG_HOST_ASSERT(plan->numel() >= 1 + 3 * (active + (rows - active) / target_tile));
    }
    const c10::cuda::CUDAGuard guard(inverse.device());
    const auto prop = at::cuda::getDeviceProperties(inverse.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 0);
    const auto kernel = jit->compile("sm80_compact_moe_route", std::format(R"(
#include <deep_gemm/impls/sm80_compact_moe_route.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::sm80::sm80_compact_moe_route_impl<{}>);
}}
)", plan.has_value()), {.arch = "80"});
    jit->launch(kernel, {.grid_dim = dim3(1), .block_dim = dim3(256)},
                sorted_routes.data_ptr<int>(), tile_experts.data_ptr<int>(), padded_rows.data_ptr<int>(),
                inverse.data_ptr<int>(), route_slots.data_ptr<int>(), counts.data_ptr<int>(),
                plan ? plan->data_ptr<int>() : nullptr, int(rows), int(experts), source_tile, target_tile);
}

// Build compact MoE routes (`inverse`, `route_slots`, `counts`) directly from `topk_ids` in 1 CTA (`rows <= 1024`).
static void build_moe_route(const torch::Tensor& topk_ids, const torch::Tensor& inverse,
                             const torch::Tensor& route_slots, const torch::Tensor& counts,
                             const int tile_m, const std::optional<torch::Tensor>& plan) {
    DG_HOST_ASSERT(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
                   (topk_ids.scalar_type() == torch::kInt32 || topk_ids.scalar_type() == torch::kInt64));
    const auto check = [&](const torch::Tensor& t) {
        DG_HOST_ASSERT(t.device() == topk_ids.device() && t.scalar_type() == torch::kInt32 &&
                       t.dim() == 1 && t.is_contiguous());
    };
    for (const auto& t : {inverse, route_slots, counts})
        check(t);
    const auto rows = topk_ids.numel(), experts = counts.numel();
    DG_HOST_ASSERT(rows > 0 && rows <= 1024 && experts > 0 && experts <= 256 &&
                   inverse.numel() == rows && route_slots.numel() == rows && tile_m > 0 && tile_m <= 256);
    if (plan) {
        check(*plan);
        const auto active = std::min(rows, experts);
        DG_HOST_ASSERT(plan->numel() >= 1 + 3 * (active + (rows - active) / tile_m));
    }
    const c10::cuda::CUDAGuard guard(topk_ids.device());
    const auto prop = at::cuda::getDeviceProperties(topk_ids.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 0);
    const auto kernel = jit->compile("sm80_build_moe_route", std::format(R"(
#include <deep_gemm/impls/sm80_build_moe_route.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::sm80::sm80_build_moe_route_impl<{}, {}>);
}}
)", topk_ids.scalar_type() == torch::kInt32 ? "int" : "int64_t", plan.has_value()), {.arch = "80"});
    jit->launch(kernel, {.grid_dim = dim3(1), .block_dim = dim3(256)},
                topk_ids.data_ptr(), inverse.data_ptr<int>(), route_slots.data_ptr<int>(),
                counts.data_ptr<int>(), plan ? plan->data_ptr<int>() : nullptr,
                int(rows), int(experts), tile_m);
}

static void register_apis(pybind11::module_& module) {
    namespace py = pybind11;
    module.def("build_moe_route", &build_moe_route, py::arg("topk_ids"), py::arg("inverse"),
               py::arg("route_slots"), py::arg("counts"), py::arg("tile_m"),
               py::arg("plan") = std::nullopt);
    module.def("compact_moe_route", &compact_moe_route,
               py::arg("sorted_routes"), py::arg("tile_experts"), py::arg("padded_rows"),
               py::arg("inverse"), py::arg("route_slots"), py::arg("counts"),
               py::arg("source_tile"), py::arg("target_tile"), py::arg("plan") = std::nullopt);
}

}  // namespace deep_gemm::moe_route
