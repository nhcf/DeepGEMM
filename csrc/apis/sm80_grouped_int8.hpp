// Pybind11 C++ APIs for SM80 INT8 grouped GEMMs (nopad/labeled, contiguous, masked, routed)
// and runtime LUT management (`set_sm80_int8_lut_entry`, `clear_sm80_int8_lut`, `get_sm80_int8_lut_entries`).
#pragma once

#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>

#include "../jit_kernels/impls/sm80_m_grouped_int8_gemm.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::gemm {

using Int8WithScale = std::pair<torch::Tensor, torch::Tensor>;

// Parse a Python override or LUT config dictionary into `SM80Int8Config`.
static SM80Int8Config parse_sm80_config_dict(const pybind11::dict& d) {
    SM80Int8Config cfg;
    if (d.contains("kind")) {
        const auto kind_obj = d["kind"];
        if (pybind11::isinstance<pybind11::int_>(kind_obj)) {
            cfg.kind = static_cast<SM80Int8KernelKind>(kind_obj.cast<int>());
        } else {
            const auto ks = kind_obj.cast<std::string>();
            if (ks == "grouped") cfg.kind = SM80Int8KernelKind::Grouped;
            else if (ks == "short_k") cfg.kind = SM80Int8KernelKind::ShortK;
            else if (ks == "short_k_narrow") cfg.kind = SM80Int8KernelKind::ShortKNarrow;
            else if (ks == "prefill") cfg.kind = SM80Int8KernelKind::Prefill;
            else DG_HOST_ASSERT(false && "Unknown SM80 INT8 kernel kind");
        }
    }
    if (d.contains("row_groups")) cfg.row_groups = d["row_groups"].cast<int>();
    if (d.contains("warps")) cfg.warps = d["warps"].cast<int>();
    if (d.contains("block_k")) cfg.block_k = d["block_k"].cast<int>();
    if (d.contains("stages")) cfg.stages = d["stages"].cast<int>();
    if (d.contains("inline_plan")) cfg.inline_plan = d["inline_plan"].cast<bool>();
    if (d.contains("swizzle")) cfg.swizzle = d["swizzle"].cast<bool>();
    return cfg;
}

static std::optional<SM80Int8Config> parse_optional_sm80_config(const pybind11::object& configs) {
    if (configs.is_none())
        return std::nullopt;
    DG_HOST_ASSERT(pybind11::isinstance<pybind11::dict>(configs) && "SM80 INT8 configs must be None or a dict");
    return parse_sm80_config_dict(configs.cast<pybind11::dict>());
}

// Validate tensor shapes/dtypes/devices and dispatch SM80 INT8 grouped GEMM on SM80 GPUs.
static void run_sm80_grouped_int8(const Int8WithScale& lhs, const Int8WithScale& rhs,
                                 const torch::Tensor& out, const torch::Tensor& metadata,
                                 const sm80::Layout layout, const int expected_m,
                                 const std::optional<torch::Tensor>& m_indices,
                                 const pybind11::object& configs,
                                 const std::optional<torch::Tensor>& route_slots = std::nullopt,
                                 const std::optional<torch::Tensor>& route_weights = std::nullopt,
                                 const std::optional<torch::Tensor>& gather_indices = std::nullopt) {
    const auto& [a, sa] = lhs;
    const auto& [b, sb] = rhs;
    const bool masked = layout == sm80::Masked;
    const bool counts = layout == sm80::Compact || masked;
    const auto override_cfg = parse_optional_sm80_config(configs);
    DG_HOST_ASSERT(a.is_cuda() && expected_m >= 0);
    const bool gather_a = gather_indices.has_value();
    DG_HOST_ASSERT(a.dim() == (masked ? 3 : 2) && b.dim() == 3);
    const auto experts = b.size(0), n = b.size(1), k = b.size(2);
    // In GatherA mode, `a` is `[B_tokens, K]` while output rows `m` comes from `gather_indices`.
    const auto m = gather_a ? gather_indices->size(0) : a.size(-2);
    DG_HOST_ASSERT(experts > 0 && experts <= 4096 && n > 0 && n <= 65535 * 32 && k > 0 && k <= 131071);
    DG_HOST_ASSERT(m <= (INT32_MAX - 64) / (masked ? experts : 1));
    DG_HOST_ASSERT(a.size(-1) == k && (!masked || a.size(0) == experts));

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
    const bool routed = route_slots.has_value();
    check(out, routed ? torch::kFloat32 : torch::kBFloat16);
    if (routed) {
        DG_HOST_ASSERT(!gather_a && layout == sm80::Compact && m <= 256 && m <= experts * 8 && route_weights);
        check(*route_slots, torch::kInt32);
        check(*route_weights, torch::kFloat32);
        DG_HOST_ASSERT(route_slots->dim() == 1 && route_slots->numel() == m &&
                       route_weights->dim() == 1 && route_weights->numel() == m);
    }
    if (gather_a) {
        DG_HOST_ASSERT(layout == sm80::Compact && !masked && a.dim() == 2 && a.size(0) > 0);
        check(*gather_indices, torch::kInt32);
        DG_HOST_ASSERT(gather_indices->dim() == 1);
    }
    check(metadata, torch::kInt32);
    if (m_indices.has_value()) {
        check(*m_indices, torch::kInt32);
        DG_HOST_ASSERT(m_indices->dim() == 1 && m_indices->size(0) == m);
    }
    DG_HOST_ASSERT(metadata.dim() == 1 && metadata.size(0) == (counts ? experts : m));
    if (gather_a) {
        DG_HOST_ASSERT(out.dim() == 2 && out.size(0) == m && out.size(1) == n);
        check_scale(sa, a.sizes().slice(0, 1));
    } else {
        const auto leading = a.sizes().slice(0, a.dim() - 1);
        DG_HOST_ASSERT(out.dim() == a.dim() && out.size(-1) == n &&
                       out.sizes().slice(0, out.dim() - 1) == leading);
        check_scale(sa, leading);
    }
    check_scale(sb, b.sizes().slice(0, 2));

    const c10::cuda::CUDAGuard guard(a.device());
    const auto prop = at::cuda::getDeviceProperties(a.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 0 && "SM80 INT8 grouped GEMM requires compute capability 8.0");
    if (m == 0)
        return;

    const auto desc = GemmDesc {
        .gemm_type = masked ? GemmType::MGroupedMasked : GemmType::MGroupedContiguous,
        .kernel_type = KernelType::Kernel1D1D,
        .m = int(m), .n = int(n), .k = int(k), .num_groups = int(experts),
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(), .cd_dtype = out.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = prop->multiProcessorCount, .tc_util = 100, .compiled_dims = "",
        .ensure_zero_padding = layout == sm80::Contiguous,
        .expected_m = expected_m,
    };
    const auto problem = sm80::Problem {
        .a = a.data_ptr<int8_t>(), .as = sa.data_ptr<float>(),
        .b = b.data_ptr<int8_t>(), .bs = sb.data_ptr<float>(),
        .out = routed ? nullptr : reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        .metadata = metadata.data_ptr<int>(), .plan = nullptr,
        .m = desc.m, .n = desc.n, .k = desc.k, .experts = desc.num_groups,
        .routed_out = routed ? out.data_ptr<float>() : nullptr,
        .route_slots = routed ? route_slots->data_ptr<int>() : (gather_a ? gather_indices->data_ptr<int>() : nullptr),
        .route_weights = routed ? route_weights->data_ptr<float>() : nullptr,
    };
    SM80MGroupedInt8GemmRuntime::compile_and_launch(desc, layout, problem, a.device(), override_cfg);
}

// Dispatch Compact layout when `m_rows` is given (with optional `gather_indices`), or Labeled otherwise.
static void m_grouped_gemm_int8_int8_bf16_nt_nopad(
    const std::pair<torch::Tensor, torch::Tensor>& lhs,
    const std::pair<torch::Tensor, torch::Tensor>& rhs,
    const torch::Tensor& out, const std::optional<torch::Tensor>& m_indices,
    const std::optional<torch::Tensor>& m_rows,
    const pybind11::object& configs,
    const std::optional<torch::Tensor>& gather_indices) {
    if (m_rows.has_value()) {
        run_sm80_grouped_int8(lhs, rhs, out, *m_rows, sm80::Compact, 0, m_indices, configs,
                              std::nullopt, std::nullopt, gather_indices);
    } else {
        DG_HOST_ASSERT(!gather_indices.has_value() && "gather_indices requires m_rows compact layout");
        DG_HOST_ASSERT(m_indices.has_value() && "a row label is required when m_rows is absent");
        run_sm80_grouped_int8(lhs, rhs, out, *m_indices, sm80::Labeled, 0, std::nullopt, configs);
    }
}

static void m_grouped_gemm_int8_int8_bf16_nt_contiguous(
    const std::pair<torch::Tensor, torch::Tensor>& lhs,
    const std::pair<torch::Tensor, torch::Tensor>& rhs,
    const torch::Tensor& out, const torch::Tensor& m_indices,
    const pybind11::object& configs) {
    run_sm80_grouped_int8(lhs, rhs, out, m_indices, sm80::Contiguous, 0, std::nullopt, configs);
}

static void m_grouped_gemm_int8_int8_bf16_nt_masked(
    const std::pair<torch::Tensor, torch::Tensor>& lhs,
    const std::pair<torch::Tensor, torch::Tensor>& rhs,
    const torch::Tensor& out, const torch::Tensor& masked_m,
    const int expected_m, const pybind11::object& configs) {
    run_sm80_grouped_int8(lhs, rhs, out, masked_m, sm80::Masked, expected_m, std::nullopt, configs);
}

// Fused compact GEMM + weighted scatter epilogue into `[routes, N]` FP32 `output`.
static void m_grouped_gemm_int8_int8_bf16_nt_routed(
    const std::pair<torch::Tensor, torch::Tensor>& lhs,
    const std::pair<torch::Tensor, torch::Tensor>& rhs,
    const torch::Tensor& output, const torch::Tensor& counts,
    const torch::Tensor& route_slots, const torch::Tensor& route_weights,
    const pybind11::object& configs) {
    run_sm80_grouped_int8(lhs, rhs, output, counts, sm80::Compact, 0, std::nullopt,
                         configs, route_slots, route_weights);
}

static void set_sm80_int8_lut_entry_py(const int layout, const int num_groups, const int n, const int k,
                                       const int m_max, const pybind11::dict& config) {
    set_sm80_int8_lut_entry(layout, num_groups, n, k, m_max, parse_sm80_config_dict(config));
}

static pybind11::list get_sm80_int8_lut_entries_py() {
    pybind11::list out;
    for (const auto& [key, entries] : get_sm80_int8_lut_entries()) {
        pybind11::list py_entries;
        for (const auto& e : entries) {
            pybind11::dict d;
            d["m_max"] = e.m_max;
            d["kind"] = static_cast<int>(e.config.kind);
            d["row_groups"] = e.config.row_groups;
            d["warps"] = e.config.warps;
            d["block_k"] = e.config.block_k;
            d["stages"] = e.config.stages;
            d["inline_plan"] = e.config.inline_plan;
            d["swizzle"] = e.config.swizzle;
            py_entries.append(d);
        }
        pybind11::dict item;
        item["layout"] = key.layout;
        item["num_groups"] = key.num_groups;
        item["n"] = key.n;
        item["k"] = key.k;
        item["entries"] = py_entries;
        out.append(item);
    }
    return out;
}

static void register_sm80_grouped_int8_apis(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("m_grouped_gemm_int8_int8_bf16_nt_routed", &m_grouped_gemm_int8_int8_bf16_nt_routed,
          py::arg("lhs"), py::arg("rhs"), py::arg("output"), py::arg("counts"),
          py::arg("route_slots"), py::arg("route_weights"), py::arg("configs") = py::none());
    m.def("m_grouped_gemm_int8_int8_bf16_nt_nopad", &m_grouped_gemm_int8_int8_bf16_nt_nopad,
          py::arg("lhs"), py::arg("rhs"), py::arg("out"), py::arg("m_indices"),
          py::arg("m_rows") = std::nullopt, py::arg("configs") = py::none(),
          py::arg("gather_indices") = std::nullopt);
    m.def("m_grouped_gemm_int8_int8_bf16_nt_contiguous", &m_grouped_gemm_int8_int8_bf16_nt_contiguous,
          py::arg("lhs"), py::arg("rhs"), py::arg("out"), py::arg("m_indices"),
          py::arg("configs") = py::none());
    m.def("m_grouped_gemm_int8_int8_bf16_nt_masked", &m_grouped_gemm_int8_int8_bf16_nt_masked,
          py::arg("lhs"), py::arg("rhs"), py::arg("out"), py::arg("masked_m"),
          py::arg("expected_m"), py::arg("configs") = py::none());
    m.def("set_sm80_int8_lut_entry", &set_sm80_int8_lut_entry_py,
          py::arg("layout"), py::arg("num_groups"), py::arg("n"), py::arg("k"),
          py::arg("m_max"), py::arg("config"));
    m.def("clear_sm80_int8_lut", &clear_sm80_int8_lut);
    m.def("get_sm80_int8_lut_entries", &get_sm80_int8_lut_entries_py);
}

}  // namespace deep_gemm::gemm
