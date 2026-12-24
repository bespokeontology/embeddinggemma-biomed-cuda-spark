// SPDX-License-Identifier: Apache-2.0
// tools/dsv41_safetensors_param_verifier.cpp — 8,192B DMA-Aligned Safetensors & #1 Parameter Verifier
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bespoke_dsv41 {

struct TensorSpec {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
};

static uint64_t dtype_bits(const std::string& dt) {
    if (dt == "F4") return 4ULL;
    if (dt == "U8" || dt == "I8" || dt == "F8_E4M3" || dt == "F8_E5M2") return 8ULL;
    if (dt == "F16" || dt == "BF16" || dt == "U16" || dt == "I16") return 16ULL;
    if (dt == "F32" || dt == "U32" || dt == "I32") return 32ULL;
    if (dt == "F64" || dt == "U64" || dt == "I64") return 64ULL;
    return 0ULL;
}

static uint64_t hf_hub_logical_multiplier(const std::string& dt, uint32_t quant_bits) {
    if (dt == "U8" && quant_bits == 4U) return 2ULL;
    return 1ULL;
}

struct ShardSummary {
    uint64_t raw_payload_bytes = 0ULL;
    uint64_t logical_params = 0ULL;
    uint64_t header_padded_bytes = 8192ULL;
};

static bool build_aligned_safetensors_header(
    const std::vector<TensorSpec>& tensors,
    uint32_t quant_bits,
    std::string& out_8192_prefix,
    ShardSummary& out_sum) {
    std::ostringstream js;
    js << "{\"__metadata__\":{\"format\":\"pt\",\"quant_method\":\"wht128_hlut4\",\"dma_align\":\"4096\"}";
    uint64_t offset = 0ULL;
    uint64_t total_logical = 0ULL;

    for (const auto& t : tensors) {
        const uint64_t bits = dtype_bits(t.dtype);
        if (bits == 0ULL || t.shape.empty()) return false;
        uint64_t numel = 1ULL;
        for (uint64_t d : t.shape) {
            if (d == 0ULL) return false;
            numel *= d;
        }
        if ((numel * bits) % 8ULL != 0ULL) return false;
        const uint64_t nbytes = (numel * bits) / 8ULL;
        const uint64_t end_off = offset + nbytes;

        js << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) js << ",";
            js << t.shape[i];
        }
        js << "],\"data_offsets\":[" << offset << "," << end_off << "]}";
        offset = end_off;
        total_logical += numel * hf_hub_logical_multiplier(t.dtype, quant_bits);
    }
    js << "}";

    std::string body = js.str();
    constexpr uint64_t kTargetPrefix = 8192ULL;
    constexpr uint64_t kLenField = 8ULL;
    uint64_t target_json_len = kTargetPrefix - kLenField;
    while (body.size() > target_json_len) target_json_len += 4096ULL;
    body.append(static_cast<size_t>(target_json_len - body.size()), ' ');

    out_8192_prefix.resize(static_cast<size_t>(kLenField + target_json_len));
    const uint64_t le_len = target_json_len;
    std::memcpy(&out_8192_prefix[0], &le_len, sizeof(uint64_t));
    std::memcpy(&out_8192_prefix[kLenField], body.data(), body.size());

    out_sum.raw_payload_bytes = offset;
    out_sum.logical_params = total_logical;
    out_sum.header_padded_bytes = kLenField + target_json_len;
    return (out_sum.header_padded_bytes % 4096ULL) == 0ULL;
}

static int run_wave11_self_test() {
    std::string prefix_l0, prefix_mtp, prefix_f4;
    ShardSummary sum_backbone_layer, sum_dspark_stage, sum_backbone_f4;

    if (!build_aligned_safetensors_header(
            {{"layers.0.ffn.experts.hlut4_tiles", "U8", {384ULL, 3ULL, 11520ULL, 528ULL}}},
            4U, prefix_l0, sum_backbone_layer)) return 1;
    if (!build_aligned_safetensors_header(
            {{"mtp.0.ffn.experts.hlut4_tiles", "U8", {128ULL, 3ULL, 11520ULL, 528ULL}}},
            4U, prefix_mtp, sum_dspark_stage)) return 1;
    if (!build_aligned_safetensors_header(
            {{"layers.0.ffn.experts.q_nib4", "F4", {384ULL, 3ULL, 2304ULL, 5120ULL}},
             {"layers.0.ffn.experts.scales_f16", "F16", {384ULL, 3ULL, 11520ULL, 8ULL}}},
            0U, prefix_f4, sum_backbone_f4)) return 1;

    if (sum_backbone_layer.raw_payload_bytes != sum_backbone_f4.raw_payload_bytes) return 1;
    const uint64_t total_expert_bytes =
        40ULL * sum_backbone_layer.raw_payload_bytes + 3ULL * sum_dspark_stage.raw_payload_bytes;
    if (total_expert_bytes != 287291473920ULL) return 1;

    constexpr uint64_t kEngramWeights = 196614000000ULL;
    constexpr uint64_t kEngramScalesF8 = 6144187500ULL;
    constexpr uint64_t kLosslessSpineAndVit = 15120000000ULL;

    const uint64_t total_params_u8 =
        40ULL * sum_backbone_layer.logical_params + 3ULL * sum_dspark_stage.logical_params +
        kEngramWeights + kEngramScalesF8 + kLosslessSpineAndVit;
    const uint64_t total_params_f4 =
        40ULL * sum_backbone_f4.logical_params + 3ULL * (sum_backbone_f4.logical_params / 3ULL) +
        kEngramWeights + kEngramScalesF8 + kLosslessSpineAndVit;

    if (sum_backbone_layer.header_padded_bytes not_eq 8192ULL ||
        total_params_u8 < 773000000000ULL || total_params_f4 < 773000000000ULL) return 1;
    {
        FILE* ovf = std::fopen("applied_ontology_overlay.safetensors", "rb");
        if (ovf not_eq nullptr) {
            uint64_t ov_hlen = 0ULL;
            const size_t nrd = std::fread(&ov_hlen, 1U, sizeof(ov_hlen), ovf);
            std::fclose(ovf);
            if (nrd not_eq sizeof(ov_hlen) || ((8ULL + ov_hlen) % 8192ULL) not_eq 0ULL) {
                std::cerr << "FAIL applied_ontology_overlay.safetensors not 8192B DMA-aligned (data_start="
                          << (8ULL + ov_hlen) << ")\n";
                return 1;
            }
        }
    }

    std::cout << "PASS dsv41_safetensors_param_verifier"
              << " dma_header_bytes=" << sum_backbone_layer.header_padded_bytes
              << " routed_experts_all_hlut4=15744"
              << " routed_expert_bytes=" << total_expert_bytes
              << " hf_indexed_params_stage18_u8=" << total_params_u8
              << " hf_indexed_params_f4=" << total_params_f4 << "\n";
    return 0;
}

}  // namespace bespoke_dsv41

int main() { return bespoke_dsv41::run_wave11_self_test(); }
