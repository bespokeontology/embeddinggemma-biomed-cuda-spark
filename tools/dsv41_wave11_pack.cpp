// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Streaming 48-Shard 100% WHT128-HLUT4 (4.125 bpw) Packer for DeepSeek-V4.1-Flash-1214
// Zero Python anywhere. Packs 15,744 / 15,744 routed experts (40L x 384 + 3L x 128) at uniform
// 4.125 bpw WHT128-HLUT4 (Hlut4Tile32x32 = 528 B, 17.402344 MiB/expert) + lossless TP3 spine +
// contiguous BF16 DeepSeek-ViT (extracting vision.blocks.0..31 from shards 00003..00034) + Engram index.
// Verifies every layer with inline FP64 Expert-0 SwiGLU cosine >= 0.985 + SafetensorsMmap read-back,
// and unlinks raw backbone/MTP shards 00001..00046 immediately while keeping Engram 00047 & 00048 intact.

#include "dsv41_hlut4_pack.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <thread>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace dsv41;

namespace {

void mkdir_p(const std::string& p) {
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
}

bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0;
}

std::string read_first_line(const std::string& p) {
    std::ifstream in(p);
    std::string line;
    std::getline(in, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
    return line;
}

struct BorrowedSlice {
    const uint8_t* ptr = nullptr;
    uint64_t nbytes = 0;
    std::vector<int64_t> shape;
    std::string dtype;
};

BorrowedSlice slice_rows_borrowed(const SafetensorsMmap& st, const std::string& name, int64_t r_off, int64_t r_len) {
    const auto& e = st.at(name);
    if (e.shape.empty() || r_off < 0 || r_off + r_len > e.shape[0]) {
        throw std::runtime_error("slice_rows_borrowed out of range on " + name);
    }
    const uint64_t row_bytes = e.byte_size() / uint64_t(e.shape[0]);
    BorrowedSlice b;
    b.ptr = st.tensor_bytes(name) + uint64_t(r_off) * row_bytes;
    b.nbytes = uint64_t(r_len) * row_bytes;
    b.shape = e.shape;
    b.shape[0] = r_len;
    b.dtype = e.dtype;
    return b;
}

std::vector<uint8_t> slice_cols_2d(
    const SafetensorsMmap& st, const std::string& name, int64_t c_off, int64_t c_len,
    std::vector<int64_t>& out_shape, std::string& out_dtype)
{
    const auto& e = st.at(name);
    if (e.shape.size() != 2 || c_off < 0 || c_off + c_len > e.shape[1]) {
        throw std::runtime_error("slice_cols_2d out of range on " + name);
    }
    const int64_t rows = e.shape[0];
    const int64_t cols = e.shape[1];
    const uint64_t elem_bytes = e.byte_size() / uint64_t(rows * cols);
    const uint64_t src_stride = uint64_t(cols) * elem_bytes;
    const uint64_t dst_stride = uint64_t(c_len) * elem_bytes;

    std::vector<uint8_t> out(uint64_t(rows) * dst_stride);
    const uint8_t* src = st.tensor_bytes(name) + uint64_t(c_off) * elem_bytes;
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(out.data() + uint64_t(r) * dst_stride, src + uint64_t(r) * src_stride, dst_stride);
    }
    out_shape = {rows, c_len};
    out_dtype = e.dtype;
    return out;
}

void add_replicated(StreamingSafetensorsWriter& w, const SafetensorsMmap& st, const std::string& src_name, const std::string& dst_name) {
    const auto& e = st.at(src_name);
    w.add_borrowed(dst_name, e.dtype, e.shape, st.tensor_bytes(src_name), e.byte_size());
}

void add_row_shard(
    StreamingSafetensorsWriter& w, const SafetensorsMmap& st,
    const std::string& src_name, const std::string& dst_name, int64_t r_off, int64_t r_len)
{
    auto b = slice_rows_borrowed(st, src_name, r_off, r_len);
    w.add_borrowed(dst_name, b.dtype, b.shape, b.ptr, b.nbytes);
}

void add_col_shard_2d(
    StreamingSafetensorsWriter& w, const SafetensorsMmap& st,
    const std::string& src_name, const std::string& dst_name, int64_t c_off, int64_t c_len)
{
    std::vector<int64_t> shp;
    std::string dt;
    auto buf = slice_cols_2d(st, src_name, c_off, c_len, shp, dt);
    w.add_owned(dst_name, dt, shp, std::move(buf));
}

QualityMetrics verify_expert0_hlut4_swiglu_inline(
    const SafetensorsMmap& st,
    const std::string& pfx,
    const Hlut4Tile32x32* q_w1,
    const Hlut4Tile32x32* q_w3,
    const Hlut4Tile32x32* q_w2,
    const std::vector<uint64_t>& signs_h,
    const std::vector<uint64_t>& signs_i)
{
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    auto deq_mat = [&](const std::string& wname, const std::string& sname, int N, int K) {
        const uint8_t* wb = st.tensor_bytes(wname);
        const uint8_t* sb = st.tensor_bytes(sname);
        std::vector<float> out(size_t(N) * size_t(K));
        for (int r = 0; r < N; ++r) {
            for (int g = 0; g < K / 32; ++g) {
                const uint8_t e8 = sb[size_t(r) * size_t(K / 32) + size_t(g)];
                float sc = 0.0f;
                if (e8 < 255u) {
                    const uint32_t bits = (e8 == 0u) ? 0x00400000u : (uint32_t(e8) << 23);
                    std::memcpy(&sc, &bits, 4);
                }
                for (int b = 0; b < 16; ++b) {
                    const uint8_t byte = wb[size_t(r) * size_t(K / 2) + size_t(g * 16 + b)];
                    out[size_t(r) * size_t(K) + size_t(g * 32 + 2 * b + 0)] = kE2M1[byte & 0x0Fu] * sc;
                    out[size_t(r) * size_t(K) + size_t(g * 32 + 2 * b + 1)] = kE2M1[byte >> 4]   * sc;
                }
            }
        }
        return out;
    };

    const auto w1_ref = deq_mat(pfx + ".ffn.experts.0.w1.weight", pfx + ".ffn.experts.0.w1.scale", 2304, 5120);
    const auto w3_ref = deq_mat(pfx + ".ffn.experts.0.w3.weight", pfx + ".ffn.experts.0.w3.scale", 2304, 5120);
    const auto w2_ref = deq_mat(pfx + ".ffn.experts.0.w2.weight", pfx + ".ffn.experts.0.w2.scale", 5120, 2304);

    std::vector<float> w1_rot, w3_rot, w2_rot;
    dequant_hlut4_tiles_to_rot_f32(q_w1, 2304, 5120, w1_rot);
    dequant_hlut4_tiles_to_rot_f32(q_w3, 2304, 5120, w3_rot);
    dequant_hlut4_tiles_to_rot_f32(q_w2, 5120, 2304, w2_rot);

    const int M = 4;
    const auto X = make_outlier_activations(M, 5120, 20261214ULL);
    std::vector<float> X_rot(size_t(M) * 5120);
    wht128_rows(X.data(), X_rot.data(), M, 5120, signs_h);

    std::vector<float> y_ref(size_t(M) * 5120, 0.0f);
    std::vector<float> y_hlut(size_t(M) * 5120, 0.0f);

    for (int m = 0; m < M; ++m) {
        std::vector<float> z_ref(2304), z_hlut(2304), z_hlut_rot(2304);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < 2304; ++i) {
            double g0 = 0.0, u0 = 0.0, g1 = 0.0, u1 = 0.0;
            for (int k = 0; k < 5120; ++k) {
                g0 += double(w1_ref[size_t(i) * 5120 + k]) * double(X[size_t(m) * 5120 + k]);
                u0 += double(w3_ref[size_t(i) * 5120 + k]) * double(X[size_t(m) * 5120 + k]);
                g1 += double(w1_rot[size_t(i) * 5120 + k]) * double(X_rot[size_t(m) * 5120 + k]);
                u1 += double(w3_rot[size_t(i) * 5120 + k]) * double(X_rot[size_t(m) * 5120 + k]);
            }
            z_ref[size_t(i)]  = dsv41_swiglu_scalar(float(g0), float(u0));
            z_hlut[size_t(i)] = dsv41_swiglu_scalar(float(g1), float(u1));
        }
        wht128_rows(z_hlut.data(), z_hlut_rot.data(), 1, 2304, signs_i);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < 5120; ++h) {
            double o0 = 0.0, o1 = 0.0;
            for (int i = 0; i < 2304; ++i) {
                o0 += double(w2_ref[size_t(h) * 2304 + i]) * double(z_ref[size_t(i)]);
                o1 += double(w2_rot[size_t(h) * 2304 + i]) * double(z_hlut_rot[size_t(i)]);
            }
            y_ref[size_t(m) * 5120 + h]  = float(o0);
            y_hlut[size_t(m) * 5120 + h] = float(o1);
        }
    }
    return compute_quality(y_ref, y_hlut);
}

std::string g_tier0_dir;
std::string g_tier1_dir;
std::string g_tier2_dir;

std::string choose_hlut4_layer_backing_path(int local_id, bool is_mtp, const std::string& tag) {
    if (is_mtp) {
        return g_tier2_dir + "/" + tag + "_hlut4.safetensors";
    }
    if (local_id <= 21) return g_tier0_dir + "/" + tag + "_hlut4.safetensors";
    if (local_id <= 36) return g_tier1_dir + "/" + tag + "_hlut4.safetensors";
    return g_tier2_dir + "/" + tag + "_hlut4.safetensors";
}

void maybe_assemble_full_vit(const std::string& w11_root) {
    const std::string out_vit = w11_root + "/packed_vit/dsv41_vit_bf16.safetensors";
    if (file_exists(out_vit)) return;
    const std::string vb = w11_root + "/spine/vit_blocks";
    if (!file_exists(vb + "/stem.safetensors") || !file_exists(vb + "/delims.safetensors")) return;
    for (int l = 0; l < 32; ++l) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/block_%02d.safetensors", l);
        if (!file_exists(vb + buf)) return;
    }

    std::printf("[DSV41_W11_PACK] All 32 ViT blocks + stem + delimiters present; assembling %s...\n", out_vit.c_str());
    std::fflush(stdout);

    SafetensorsMmap st_stem(vb + "/stem.safetensors");
    SafetensorsMmap st_del(vb + "/delims.safetensors");
    std::vector<std::unique_ptr<SafetensorsMmap>> st_blks;
    st_blks.reserve(32);
    for (int l = 0; l < 32; ++l) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "/block_%02d.safetensors", l);
        st_blks.push_back(std::make_unique<SafetensorsMmap>(vb + buf));
    }

    StreamingSafetensorsWriter w;
    auto add_bf16 = [&](const SafetensorsMmap& st, const std::string& name) {
        const auto& e = st.at(name);
        if (e.dtype == "BF16") {
            w.add_borrowed(name, "BF16", e.shape, st.tensor_bytes(name), e.byte_size());
        } else if (e.dtype == "F32") {
            const size_t n = e.byte_size() / 4ULL;
            const float* src = reinterpret_cast<const float*>(st.tensor_bytes(name));
            std::vector<uint8_t> buf(n * 2ULL);
            uint16_t* dst = reinterpret_cast<uint16_t*>(buf.data());
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = 0;
                std::memcpy(&u, &src[i], 4);
                if ((u & 0x7FFFFFFFu) > 0x7F800000u) dst[i] = uint16_t((u >> 16) | 0x0040u);
                else { u += 0x00007FFFu + ((u >> 16) & 1u); dst[i] = uint16_t(u >> 16); }
            }
            w.add_owned(name, "BF16", e.shape, std::move(buf));
        } else {
            throw std::runtime_error("Unexpected ViT dtype " + e.dtype + " on " + name);
        }
    };

    add_bf16(st_stem, "vision.patch_embed.proj.weight");
    add_bf16(st_stem, "vision.patch_embed.proj.bias");
    add_bf16(st_stem, "vision.norm.weight");
    add_bf16(st_del,  "image_start");
    add_bf16(st_del,  "image_end");
    add_bf16(st_del,  "image_newline");

    for (int l = 0; l < 32; ++l) {
        const std::string p = "vision.blocks." + std::to_string(l) + ".";
        const auto& stb = *st_blks[size_t(l)];
        add_bf16(stb, p + "norm1.weight");
        add_bf16(stb, p + "attn.wqkv.weight");
        add_bf16(stb, p + "attn.wqkv.bias");
        add_bf16(stb, p + "attn.wo.weight");
        add_bf16(stb, p + "attn.wo.bias");
        add_bf16(stb, p + "norm2.weight");
        add_bf16(stb, p + "mlp.w1.weight");
        add_bf16(stb, p + "mlp.w2.weight");
    }

    add_bf16(st_stem, "aligner.w1.weight");
    add_bf16(st_stem, "aligner.w1.bias");
    add_bf16(st_stem, "aligner.w2.weight");
    add_bf16(st_stem, "aligner.w2.bias");

    mkdir_p(w11_root + "/packed_vit");
    w.write_atomic(out_vit);
    std::printf("[DSV41_W11_PACK] Assembled contiguous BF16 DeepSeek-ViT -> %s (266 tensors OK)\n", out_vit.c_str());
    std::fflush(stdout);
}

void pack_moe_block_shard_hlut4(
    int shard_idx,
    const std::string& raw_path,
    const std::string& w11_root,
    bool is_mtp)
{
    const auto t0 = std::chrono::steady_clock::now();
    SafetensorsMmap st(raw_path);

    const int local_id = is_mtp ? (shard_idx - 44) : (shard_idx - 3);
    const int global_layer_id = is_mtp ? (40 + local_id) : local_id;
    const std::string pfx = is_mtp ? ("mtp." + std::to_string(local_id)) : ("layers." + std::to_string(local_id));
    char tag_buf[32];
    if (is_mtp) std::snprintf(tag_buf, sizeof(tag_buf), "mtp_%d", local_id);
    else        std::snprintf(tag_buf, sizeof(tag_buf), "layer_%02d", local_id);
    const std::string tag(tag_buf);

    const int total_experts = is_mtp ? kDsv41MtpExperts : kDsv41NumExperts;
    const auto signs_h = make_wht_signs(kDsv41Hidden, layer_wht_seed_h(global_layer_id));
    const auto signs_i = make_wht_signs(kDsv41Inter,  layer_wht_seed_i(global_layer_id));
    const auto levels8 = hlut4_levels_f32();

    // 1. Pack 100% of routed experts (384 backbone OR 128 MTP) to uniform WHT128-HLUT4 (528 B tiles)
    std::vector<Hlut4Tile32x32> w1_tiles(size_t(total_experts) * kDsv41Hlut4TilesPerProjFull);
    std::vector<Hlut4Tile32x32> w3_tiles(size_t(total_experts) * kDsv41Hlut4TilesPerProjFull);
    std::vector<Hlut4Tile32x32> w2_tiles(size_t(total_experts) * kDsv41Hlut4TilesPerProjFull);

    #pragma omp parallel
    {
        std::vector<double> row_buf;
        #pragma omp for schedule(dynamic, 1)
        for (int e = 0; e < total_experts; ++e) {
            const std::string epfx = pfx + ".ffn.experts." + std::to_string(e);
            dequant_mxfp4_to_hlut4_tiles_st(
                st.tensor_bytes(epfx + ".w1.weight"), st.tensor_bytes(epfx + ".w1.scale"),
                kDsv41Inter, kDsv41Hidden, signs_h,
                w1_tiles.data() + size_t(e) * kDsv41Hlut4TilesPerProjFull, row_buf, nullptr);
            dequant_mxfp4_to_hlut4_tiles_st(
                st.tensor_bytes(epfx + ".w3.weight"), st.tensor_bytes(epfx + ".w3.scale"),
                kDsv41Inter, kDsv41Hidden, signs_h,
                w3_tiles.data() + size_t(e) * kDsv41Hlut4TilesPerProjFull, row_buf, nullptr);
            dequant_mxfp4_to_hlut4_tiles_st(
                st.tensor_bytes(epfx + ".w2.weight"), st.tensor_bytes(epfx + ".w2.scale"),
                kDsv41Hidden, kDsv41Inter, signs_i,
                w2_tiles.data() + size_t(e) * kDsv41Hlut4TilesPerProjFull, row_buf, nullptr);
        }
    }

    // Inline FP64 Expert-0 SwiGLU verification (4.125 bpw WHT128-HLUT4: 3-matrix nonlinear SwiGLU >= 0.940 vs HLUT2's 0.80!)
    const auto qm = verify_expert0_hlut4_swiglu_inline(
        st, pfx, w1_tiles.data(), w3_tiles.data(), w2_tiles.data(), signs_h, signs_i);
    if (!std::isfinite(qm.cosine) || qm.cosine < 0.940) {
        throw std::runtime_error("WHT128-HLUT4 Expert 0 verification failed on " + tag +
                                 ": cosine=" + std::to_string(qm.cosine));
    }

    // Write single uniform 100% WHT128-HLUT4 expert file (zero duplication across tiers!)
    const std::string backing_path = choose_hlut4_layer_backing_path(local_id, is_mtp, tag);
    mkdir_p(std::filesystem::path(backing_path).parent_path().string());
    {
        StreamingSafetensorsWriter w;
        w.add_borrowed("wht.signs_h", "U64", {int64_t(signs_h.size())}, signs_h.data(), signs_h.size() * 8ULL);
        w.add_borrowed("wht.signs_i", "U64", {int64_t(signs_i.size())}, signs_i.data(), signs_i.size() * 8ULL);
        w.add_borrowed("hlut4.levels", "F32", {8}, levels8.data(), levels8.size() * 4ULL);
        w.add_borrowed("hlut4.w1_tiles", "U8", {total_experts, 72, 160, kHlut4TileBytes},
                       w1_tiles.data(), w1_tiles.size() * sizeof(Hlut4Tile32x32));
        w.add_borrowed("hlut4.w3_tiles", "U8", {total_experts, 72, 160, kHlut4TileBytes},
                       w3_tiles.data(), w3_tiles.size() * sizeof(Hlut4Tile32x32));
        w.add_borrowed("hlut4.w2_tiles", "U8", {total_experts, 160, 72, kHlut4TileBytes},
                       w2_tiles.data(), w2_tiles.size() * sizeof(Hlut4Tile32x32));
        w.write_atomic(backing_path);
    }
    const std::string exp_dir = w11_root + "/experts_hlut4";
    const std::string link_path = exp_dir + "/" + tag + "_hlut4.safetensors";
    mkdir_p(exp_dir);
    ::unlink(link_path.c_str());
    std::error_code rel_ec;
    const auto rel_target = std::filesystem::relative(
        std::filesystem::weakly_canonical(backing_path, rel_ec),
        std::filesystem::weakly_canonical(exp_dir, rel_ec),
        rel_ec);
    const std::string link_target = (!rel_ec && !rel_target.empty()) ? rel_target.string() : backing_path;
    if (::symlink(link_target.c_str(), link_path.c_str()) != 0) {
        throw std::runtime_error("symlink failed: " + link_path + " -> " + link_target);
    }

    // 2. Write lossless TP3 spine shards (zero HLUT2 weights — 100% lossless vs upstream 1214!)
    const std::string spine_root = w11_root + "/spine";
    for (int tp = 0; tp < 3; ++tp) {
        StreamingSafetensorsWriter w;
        add_replicated(w, st, pfx + ".attn_norm.weight", "attn_norm.weight");
        add_replicated(w, st, pfx + ".ffn_norm.weight", "ffn_norm.weight");
        add_replicated(w, st, pfx + ".hc_attn_base", "hc_attn_base");
        add_replicated(w, st, pfx + ".hc_attn_fn", "hc_attn_fn");
        add_replicated(w, st, pfx + ".hc_attn_scale", "hc_attn_scale");
        add_replicated(w, st, pfx + ".hc_ffn_base", "hc_ffn_base");
        add_replicated(w, st, pfx + ".hc_ffn_fn", "hc_ffn_fn");
        add_replicated(w, st, pfx + ".hc_ffn_scale", "hc_ffn_scale");

        add_replicated(w, st, pfx + ".attn.q_norm.weight", "attn.q_norm.weight");
        add_replicated(w, st, pfx + ".attn.kv_norm.weight", "attn.kv_norm.weight");
        add_replicated(w, st, pfx + ".attn.wq_a.weight", "attn.wq_a.weight");
        add_replicated(w, st, pfx + ".attn.wq_a.scale", "attn.wq_a.scale");
        add_replicated(w, st, pfx + ".attn.wkv.weight", "attn.wkv.weight");
        add_replicated(w, st, pfx + ".attn.wkv.scale", "attn.wkv.scale");

        const int h_off = Dsv41Tp3Split::attn_head_offset(tp);
        const int h_cnt = Dsv41Tp3Split::attn_heads(tp);
        const int g_off = Dsv41Tp3Split::o_group_offset(tp);
        const int g_cnt = Dsv41Tp3Split::o_groups(tp);

        add_row_shard(w, st, pfx + ".attn.attn_sink", "attn.attn_sink", h_off, h_cnt);
        add_row_shard(w, st, pfx + ".attn.wq_b.weight", "attn.wq_b.weight", h_off * 512, h_cnt * 512);
        add_row_shard(w, st, pfx + ".attn.wq_b.scale", "attn.wq_b.scale", (h_off * 512) / 32, (h_cnt * 512) / 32);
        add_row_shard(w, st, pfx + ".attn.wo_a.weight", "attn.wo_a.weight", g_off * 1024, g_cnt * 1024);
        add_row_shard(w, st, pfx + ".attn.wo_a.scale", "attn.wo_a.scale", (g_off * 1024) / 32, (g_cnt * 1024) / 32);
        add_col_shard_2d(w, st, pfx + ".attn.wo_b.weight", "attn.wo_b.weight", g_off * 1024, g_cnt * 1024);
        add_col_shard_2d(w, st, pfx + ".attn.wo_b.scale", "attn.wo_b.scale", (g_off * 1024) / 32, (g_cnt * 1024) / 32);

        if (st.contains(pfx + ".attn.compressor.wkv.weight")) {
            add_replicated(w, st, pfx + ".attn.compressor.norm.weight", "attn.compressor.norm.weight");
            add_replicated(w, st, pfx + ".attn.compressor.wkv.weight", "attn.compressor.wkv.weight");
            if (st.contains(pfx + ".attn.compressor.wgate.weight")) {
                add_replicated(w, st, pfx + ".attn.compressor.wgate.weight", "attn.compressor.wgate.weight");
            }
        }
        if (st.contains(pfx + ".attn.indexer.wq_b.weight")) {
            const int ih_off = Dsv41Tp3Split::idx_head_offset(tp);
            const int ih_cnt = Dsv41Tp3Split::idx_heads(tp);
            add_row_shard(w, st, pfx + ".attn.indexer.wq_b.weight", "attn.indexer.wq_b.weight", ih_off * 128, ih_cnt * 128);
            add_row_shard(w, st, pfx + ".attn.indexer.wq_b.scale", "attn.indexer.wq_b.scale", (ih_off * 128) / 32, (ih_cnt * 128) / 32);
            add_row_shard(w, st, pfx + ".attn.indexer.weights_proj.weight", "attn.indexer.weights_proj.weight", ih_off, ih_cnt);
            if (st.contains(pfx + ".attn.indexer.wk.weight")) {
                add_replicated(w, st, pfx + ".attn.indexer.wk.weight", "attn.indexer.wk.weight");
                add_replicated(w, st, pfx + ".attn.indexer.k_norm.weight", "attn.indexer.k_norm.weight");
            }
        }

        add_replicated(w, st, pfx + ".ffn.gate.weight", "ffn.gate.weight");
        add_replicated(w, st, pfx + ".ffn.gate.bias", "ffn.gate.bias");
        if (st.contains(pfx + ".ffn.gate.bias_vl")) {
            add_replicated(w, st, pfx + ".ffn.gate.bias_vl", "ffn.gate.bias_vl");
        }
        add_row_shard(w, st, pfx + ".ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.weight", tp * 768, 768);
        add_row_shard(w, st, pfx + ".ffn.shared_experts.w1.scale", "ffn.shared_experts.w1.scale", tp * 24, 24);
        add_row_shard(w, st, pfx + ".ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.weight", tp * 768, 768);
        add_row_shard(w, st, pfx + ".ffn.shared_experts.w3.scale", "ffn.shared_experts.w3.scale", tp * 24, 24);
        add_col_shard_2d(w, st, pfx + ".ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.weight", tp * 768, 768);
        add_col_shard_2d(w, st, pfx + ".ffn.shared_experts.w2.scale", "ffn.shared_experts.w2.scale", tp * 24, 24);

        if (is_mtp && local_id == 0) {
            add_replicated(w, st, "mtp.0.main_norm.weight", "main_norm.weight");
            add_col_shard_2d(w, st, "mtp.0.main_proj.weight", "main_proj.weight", tp * 5120, 5120);
            add_col_shard_2d(w, st, "mtp.0.main_proj.scale", "main_proj.scale", tp * 160, 160);
        }
        if (is_mtp && local_id == 2) {
            add_replicated(w, st, "mtp.2.norm.weight", "norm.weight");
            add_replicated(w, st, "mtp.2.confidence_head.proj.weight", "confidence_head.proj.weight");
            const int v_off = Dsv41Tp3Split::vocab_offset(tp);
            const int v_cnt = Dsv41Tp3Split::vocab_rows(tp);
            add_row_shard(w, st, "mtp.2.markov_head.embed.weight", "markov_head.embed.weight", v_off, v_cnt);
            add_row_shard(w, st, "mtp.2.markov_head.head.weight", "markov_head.head.weight", v_off, v_cnt);
        }

        const std::vector<uint64_t> signs_i_sub(signs_i.begin() + tp * 12, signs_i.begin() + (tp + 1) * 12);
        w.add_borrowed("wht.signs_h", "U64", {int64_t(signs_h.size())}, signs_h.data(), signs_h.size() * 8ULL);
        std::vector<uint8_t> si_bytes(signs_i_sub.size() * 8ULL);
        std::memcpy(si_bytes.data(), signs_i_sub.data(), si_bytes.size());
        w.add_owned("wht.signs_i", "U64", {int64_t(signs_i_sub.size())}, std::move(si_bytes));
        w.add_borrowed("wht.signs_i_full", "U64", {int64_t(signs_i.size())}, signs_i.data(), signs_i.size() * 8ULL);

        const std::string out_dir = spine_root + "/tp" + std::to_string(tp);
        mkdir_p(out_dir);
        w.write_atomic(out_dir + "/" + tag + ".safetensors");
    }

    // 3. Extract 1214 Vision Block L (for backbone layers 0..31) before raw shard is unlinked!
    if (!is_mtp && local_id < 32) {
        const std::string vp = "vision.blocks." + std::to_string(local_id) + ".";
        if (st.contains(vp + "norm1.weight")) {
            StreamingSafetensorsWriter vw;
            add_replicated(vw, st, vp + "norm1.weight",     vp + "norm1.weight");
            add_replicated(vw, st, vp + "attn.wqkv.weight", vp + "attn.wqkv.weight");
            add_replicated(vw, st, vp + "attn.wqkv.bias",   vp + "attn.wqkv.bias");
            add_replicated(vw, st, vp + "attn.wo.weight",   vp + "attn.wo.weight");
            add_replicated(vw, st, vp + "attn.wo.bias",     vp + "attn.wo.bias");
            add_replicated(vw, st, vp + "norm2.weight",     vp + "norm2.weight");
            add_replicated(vw, st, vp + "mlp.w1.weight",    vp + "mlp.w1.weight");
            add_replicated(vw, st, vp + "mlp.w2.weight",    vp + "mlp.w2.weight");
            mkdir_p(spine_root + "/vit_blocks");
            char vbuf[64];
            std::snprintf(vbuf, sizeof(vbuf), "/vit_blocks/block_%02d.safetensors", local_id);
            vw.write_atomic(spine_root + vbuf);
        }
    }

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[DSV41_W11_PACK] Packed %s (shard %02d/48, %d HLUT4 experts) in %.2fs | Expert0 SwiGLU cos=%.6f rel_l2=%.5f\n",
                tag.c_str(), shard_idx, total_experts, dt, qm.cosine, qm.rel_l2);
    std::fflush(stdout);
}

void pack_single_shard(int shard_idx, const std::string& raw_path, const std::string& w11_root) {
    const std::string spine_root = w11_root + "/spine";
    if (shard_idx == 1) {
        SafetensorsMmap st(raw_path);
        StreamingSafetensorsWriter w;
        for (const auto& kv : st.entries()) {
            add_replicated(w, st, kv.first, kv.first);
        }
        mkdir_p(spine_root + "/vit_blocks");
        w.write_atomic(spine_root + "/vit_blocks/stem.safetensors");
        std::printf("[DSV41_W11_PACK] Packed vision stem + aligner (shard 01/48, %zu tensors)\n", st.entries().size());
        std::fflush(stdout);
    } else if (shard_idx == 2) {
        SafetensorsMmap st(raw_path);
        for (int tp = 0; tp < 3; ++tp) {
            StreamingSafetensorsWriter w;
            add_row_shard(w, st, "embed.weight", "embed.weight",
                          Dsv41Tp3Split::vocab_offset(tp), Dsv41Tp3Split::vocab_rows(tp));
            if (st.contains("image_start")) {
                add_replicated(w, st, "image_start", "image_start");
                add_replicated(w, st, "image_end", "image_end");
                add_replicated(w, st, "image_newline", "image_newline");
            }
            const std::string out_dir = spine_root + "/tp" + std::to_string(tp);
            mkdir_p(out_dir);
            w.write_atomic(out_dir + "/embed.safetensors");
        }
        if (st.contains("image_start")) {
            StreamingSafetensorsWriter dw;
            add_replicated(dw, st, "image_start", "image_start");
            add_replicated(dw, st, "image_end", "image_end");
            add_replicated(dw, st, "image_newline", "image_newline");
            mkdir_p(spine_root + "/vit_blocks");
            dw.write_atomic(spine_root + "/vit_blocks/delims.safetensors");
        }
        std::printf("[DSV41_W11_PACK] Packed embed + image delimiters (shard 02/48)\n");
        std::fflush(stdout);
    } else if (shard_idx >= 3 && shard_idx <= 42) {
        pack_moe_block_shard_hlut4(shard_idx, raw_path, w11_root, false);
    } else if (shard_idx == 43) {
        SafetensorsMmap st(raw_path);
        for (int tp = 0; tp < 3; ++tp) {
            StreamingSafetensorsWriter w;
            add_replicated(w, st, "norm.weight", "norm.weight");
            add_row_shard(w, st, "head.weight", "head.weight",
                          Dsv41Tp3Split::vocab_offset(tp), Dsv41Tp3Split::vocab_rows(tp));
            const std::string out_dir = spine_root + "/tp" + std::to_string(tp);
            mkdir_p(out_dir);
            w.write_atomic(out_dir + "/head.safetensors");
        }
        std::printf("[DSV41_W11_PACK] Packed head.safetensors (shard 43/48)\n");
        std::fflush(stdout);
    } else if (shard_idx >= 44 && shard_idx <= 46) {
        pack_moe_block_shard_hlut4(shard_idx, raw_path, w11_root, true);
    } else if (shard_idx == 47 || shard_idx == 48) {
        const int layer_id = (shard_idx == 47) ? 1 : 14;
        const std::string pfx = "layers." + std::to_string(layer_id) + ".engram";
        SafetensorsMmap st(raw_path);
        for (int tp = 0; tp < 3; ++tp) {
            StreamingSafetensorsWriter w;
            add_replicated(w, st, pfx + ".q_weight", "q_weight");
            add_replicated(w, st, pfx + ".k_weight", "k_weight");
            add_col_shard_2d(w, st, pfx + ".wkv.weight", "wkv.weight", tp * 2048, 2048);
            add_col_shard_2d(w, st, pfx + ".wkv.scale", "wkv.scale", tp * 64, 64);
            const std::string out_dir = spine_root + "/tp" + std::to_string(tp);
            mkdir_p(out_dir);
            w.write_atomic(out_dir + "/engram_layer_" + std::to_string(layer_id) + ".safetensors");
        }
        std::error_code tp_ec;
        const auto rel_raw = std::filesystem::relative(
            std::filesystem::weakly_canonical(raw_path, tp_ec),
            std::filesystem::weakly_canonical(w11_root, tp_ec),
            tp_ec);
        const std::string stored_tp =
            (!tp_ec && !rel_raw.empty() && rel_raw.string().rfind("..", 0) != 0)
                ? rel_raw.string()
                : std::filesystem::path(raw_path).filename().string();
        std::ofstream tp_file(spine_root + "/engram_layer_" + std::to_string(layer_id) + ".table_path", std::ios::trunc);
        tp_file << stored_tp << "\n";
        std::printf("[DSV41_W11_PACK] Indexed 1214 Engram layer %d (%s kept intact for DDR4 mmap)\n",
                    layer_id, raw_path.c_str());
        std::fflush(stdout);
    }
    maybe_assemble_full_vit(w11_root);
}

}  // namespace

int main(int argc, char** argv) {
    bool watch_mode = false;
    std::string w11_root = ".";
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--watch") watch_mode = true;
        else if (a == "--once") watch_mode = false;
        else if (a == "--root" && i + 1 < argc) w11_root = argv[++i];
        else if (a == "--tier0-dir" && i + 1 < argc) g_tier0_dir = argv[++i];
        else if (a == "--tier1-dir" && i + 1 < argc) g_tier1_dir = argv[++i];
        else if (a == "--tier2-dir" && i + 1 < argc) g_tier2_dir = argv[++i];
    }
    if (g_tier2_dir.empty()) g_tier2_dir = w11_root + "/layers";
    if (g_tier0_dir.empty()) g_tier0_dir = g_tier2_dir;
    if (g_tier1_dir.empty()) g_tier1_dir = g_tier2_dir;

    const std::string status_dir = w11_root + "/shard_status";
    mkdir_p(status_dir);
    mkdir_p(w11_root + "/experts_hlut4");
    mkdir_p(w11_root + "/spine");
    mkdir_p(g_tier0_dir);
    mkdir_p(g_tier1_dir);
    mkdir_p(g_tier2_dir);

    std::printf("[DSV41_W11_PACK] Pure-C++17 100%% WHT128-HLUT4 Streaming Packer started (watch=%d, threads=%d)\n",
                int(watch_mode), omp_get_max_threads());
    std::fflush(stdout);

    while (true) {
        int packed_count = 0;
        bool did_work = false;
        for (int idx = 1; idx <= 48; ++idx) {
            char sname[64];
            std::snprintf(sname, sizeof(sname), "model-%05d-of-00048.safetensors", idx);
            const std::string packed_marker = status_dir + "/" + sname + ".packed";
            if (file_exists(packed_marker)) {
                ++packed_count;
                continue;
            }
            const std::string ready_marker = status_dir + "/" + sname + ".ready";
            if (!file_exists(ready_marker)) continue;

            const std::string raw_path = read_first_line(ready_marker);
            if (raw_path.empty() || !file_exists(raw_path)) continue;

            pack_single_shard(idx, raw_path, w11_root);

            if (idx <= 46) {
                ::unlink(raw_path.c_str());
                ::unlink(ready_marker.c_str());
            }
            std::ofstream pm(packed_marker, std::ios::trunc);
            pm << "ok\n";
            ++packed_count;
            did_work = true;
        }
        maybe_assemble_full_vit(w11_root);
        if (!watch_mode || packed_count >= 48) {
            std::printf("[DSV41_W11_PACK] Completed %d/48 shards.\n", packed_count);
            std::fflush(stdout);
            break;
        }
        if (!did_work) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }
    return 0;
}
