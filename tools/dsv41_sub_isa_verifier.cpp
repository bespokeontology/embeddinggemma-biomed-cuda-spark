// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Offline Sub-ISA Algebraic & Dissimilar-Pipeline Invariant Verifier (Stage D+ v1.2.1).
// Runs mandatory 9/9 startup fault-injection negative controls (S1..S9), audits all 4 layers
// (Layers 36..39) of an 8,192 B DMA-aligned applied_ontology_overlay.safetensors, and optionally
// audits the 129,280-vocab real-logit slab under Gate S9.
// Zero network symbols, zero Python, portable across x86_64 and aarch64.
// Any trap prints SUB_ISA_INVARIANT_TRAP and exits 70.

#include "../src/dsv41_sub_isa_invariant_gate.hpp"
#include "../src/safetensors_mmap.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct RealLogitsHeader {
    char magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t num_prompts;
    uint32_t flags;
    char corpus_sha256[64];
    char label_ref[64];
    char label_cand[64];
};
static_assert(sizeof(RealLogitsHeader) == 216U, "RealLogitsHeader must be 216 bytes");

int trap_exit(const char* what) {
    std::fprintf(stderr, "SUB_ISA_INVARIANT_TRAP: %s\n", what);
    std::fflush(stderr);
    return 70;
}

}  // namespace

int main(int argc, char** argv) {
    std::string overlay_path;
    std::string json_out = "iso-audit-pack/receipts/sub_isa_invariant_receipt.json";
    std::string real_logits_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--overlay" && i + 1 < argc) {
            overlay_path = argv[++i];
        } else if (a == "--json" && i + 1 < argc) {
            json_out = argv[++i];
        } else if (a == "--real-logits" && i + 1 < argc) {
            real_logits_path = argv[++i];
        } else if (a == "--self-test-sub-isa" || a == "--self-test") {
            // default behavior
        } else {
            std::fprintf(stderr, "Usage: %s [--self-test-sub-isa] [--overlay <applied_ontology_overlay.safetensors>] [--real-logits <stage_d_real_logits.bin>] [--json <out.json>]\n", argv[0]);
            return 2;
        }
    }

    const auto rep = dsv41::sub_isa::run_startup_self_test();
    if (!rep.pass || rep.canaries_caught != 9) {
        std::fprintf(stderr, "[SUB-ISA-GATE] FAIL startup 9/9 (caught=%d/9 trap=%d)\n",
                     rep.canaries_caught, int(rep.trap));
        return trap_exit("startup fault-injection negative control did not trap");
    }

    dsv41::sub_isa::GateS3Result overlay_s3{};
    bool has_overlay = false;
    if (!overlay_path.empty()) {
        dsv41::SafetensorsMmap st(overlay_path);
        if (st.data_base() != 8192ULL) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL overlay alignment: data_base=%llu (expected 8192)\n",
                         static_cast<unsigned long long>(st.data_base()));
            return trap_exit("overlay alignment is not 8192 B");
        }
        overlay_s3.pass = true;
        overlay_s3.layers_checked = 0;
        std::vector<float> x_probe(5120);
        for (size_t i = 0; i < x_probe.size(); ++i) {
            x_probe[i] = float(std::cos(double(i + 1) * 0.13) + 0.5 * std::sin(double(i + 1) * 0.41));
        }
        for (int layer = 36; layer <= 39; ++layer) {
            const std::string t_name = "applied_ontology.layers." + std::to_string(layer) + ".t_safe";
            const std::string q_name = "applied_ontology.layers." + std::to_string(layer) + ".q_logic";
            if (!st.contains(t_name) || !st.contains(q_name)) {
                std::fprintf(stderr, "[SUB-ISA-GATE] FAIL missing %s or %s in %s\n",
                             t_name.c_str(), q_name.c_str(), overlay_path.c_str());
                return trap_exit("overlay layer tensor missing");
            }
            const auto& ti = st.at(t_name);
            const auto& qi = st.at(q_name);
            if (ti.shape.size() < 1 || qi.shape.size() < 2) {
                std::fprintf(stderr, "[SUB-ISA-GATE] FAIL bad tensor rank for layer %d\n", layer);
                return trap_exit("overlay layer tensor rank invalid");
            }
            const size_t H = size_t(ti.shape[0]);
            const size_t R = size_t(qi.shape[1]);
            const float* t_ptr = reinterpret_cast<const float*>(st.tensor_bytes(t_name));
            const float* q_ptr = reinterpret_cast<const float*>(st.tensor_bytes(q_name));
            const auto lr = dsv41::sub_isa::verify_gate_s3_tsafe_layer(
                t_ptr, q_ptr, H, R, x_probe.data(), 1.0, 1e-6);
            overlay_s3.layers_checked++;
            overlay_s3.max_idempotence_rel_err = std::max(overlay_s3.max_idempotence_rel_err, lr.max_idempotence_rel_err);
            overlay_s3.max_fp64_idempotence_rel_err = std::max(overlay_s3.max_fp64_idempotence_rel_err, lr.max_fp64_idempotence_rel_err);
            overlay_s3.max_nullspace_orth_err = std::max(overlay_s3.max_nullspace_orth_err, lr.max_nullspace_orth_err);
            overlay_s3.max_q_orth_fro_err = std::max(overlay_s3.max_q_orth_fro_err, lr.max_q_orth_fro_err);
            if (!lr.pass) {
                overlay_s3.pass = false;
                overlay_s3.trap = lr.trap;
            }
        }
        has_overlay = true;
        if (!overlay_s3.pass || overlay_s3.layers_checked != 4) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL overlay Layers 36..39 (layers=%d idem=%.3e orth=%.3e qorth=%.3e)\n",
                         overlay_s3.layers_checked, overlay_s3.max_idempotence_rel_err,
                         overlay_s3.max_nullspace_orth_err, overlay_s3.max_q_orth_fro_err);
            return trap_exit("overlay Layers 36..39 invariant failed");
        }
    }

    bool real_logits_ok = true;
    if (!real_logits_path.empty()) {
        std::ifstream in(real_logits_path, std::ios::binary);
        if (!in.is_open()) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL cannot open real logits %s\n", real_logits_path.c_str());
            return trap_exit("real logits file unreadable");
        }
        RealLogitsHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in.good() || std::memcmp(hdr.magic, "DSV41LG1", 8U) != 0 ||
            hdr.version != 1U || hdr.vocab_size != 129280U || hdr.num_prompts == 0U) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL invalid real logits header\n");
            return trap_exit("real logits header invalid");
        }
        const size_t V = size_t(hdr.vocab_size);
        std::vector<float> ref(V), dev(V);
        in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(V * sizeof(float)));
        in.read(reinterpret_cast<char*>(dev.data()), static_cast<std::streamsize>(V * sizeof(float)));
        if (!in.good()) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL short real logits payload\n");
            return trap_exit("real logits payload truncated");
        }
        const auto s9_real = dsv41::sub_isa::verify_gate_s9_individual(
            ref.data(), dev.data(), V, nullptr, 0U, 0);
        real_logits_ok = s9_real.pass;
        std::printf("[SUB-ISA-GATE] S9 real_logits vocab=%zu nan=%zu inf=%zu negzero=%zu expham=%zu lz_ref=%zu lz_dev=%zu status=%s\n",
                    V, s9_real.nan_count, s9_real.inf_count, s9_real.neg_zero_mismatch_count,
                    s9_real.exponent_hamming_gt1_count, s9_real.lz_ref_bytes, s9_real.lz_dev_bytes,
                    s9_real.pass ? "PASS" : "FAIL");
        if (!real_logits_ok) return trap_exit("Gate S9 real-logits anomaly bound failed");
    }

    const std::string js = dsv41::sub_isa::to_json(rep, has_overlay ? &overlay_s3 : nullptr);
    {
        std::ofstream ofs(json_out);
        if (!ofs) {
            std::fprintf(stderr, "[SUB-ISA-GATE] FAIL cannot write %s\n", json_out.c_str());
            return trap_exit("cannot write sub-ISA receipt");
        }
        ofs << js;
    }
    {
        const std::string gate_receipt = "iso-audit-pack/receipts/sub_isa_invariant_gate_receipt.json";
        std::ofstream ofs(gate_receipt);
        if (ofs) ofs << js;
    }

    const auto& s3_out = has_overlay ? overlay_s3 : rep.s3;
    std::printf("[SUB-ISA-GATE] PASS | S1_range=%s | S2_int=%lld parseval=%.2e | S3_layers=%d idem=%.2e orth=%.2e qorth=%.2e | S4_circle=%.2e | S5_dmin=%.2e | S6_eta=%.2e | S7_rank=%d/%d | S8_prefix=%zu B | S9_nan=%zu | fault_injection=%d/9 | real_logits=%s\n",
                rep.s1.range_ok ? "ok" : "bad",
                static_cast<long long>(rep.s2.int_involution_max_err),
                rep.s2.fp64_parseval_rel_err,
                s3_out.layers_checked,
                s3_out.max_idempotence_rel_err,
                s3_out.max_nullspace_orth_err,
                s3_out.max_q_orth_fro_err,
                rep.s4.max_circle_err,
                rep.s5.min_diag_d,
                rep.s6.backward_eta,
                rep.s7.rank_a,
                rep.s7.rank_ae,
                rep.s8.prefix_memcmp_bytes,
                rep.s9.nan_count,
                rep.canaries_caught,
                real_logits_ok ? "PASS" : "FAIL");
    return 0;
}
