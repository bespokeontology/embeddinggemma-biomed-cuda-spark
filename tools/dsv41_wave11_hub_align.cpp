// SPDX-License-Identifier: Apache-2.0
// tools/dsv41_wave11_hub_align.cpp
// Pure-C++17 8,192 B DMA-Aligned Safetensors Hub Formatter, Standalone <20 GiB Engram Sharder,
// and Root model.safetensors.index.json Builder for DeepSeek-V4.1-Flash-1214 (Wave 11).
// Zero Python, zero .bin files, zero .part* raw splits, zero re-quantization.

#include "../src/safetensors_mmap.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint64_t kAlignBytes = 8192ULL;
constexpr uint64_t kPageBytes  = 4096ULL;

// Self-contained FIPS 180-4 SHA-256 (0 external crypto library dependencies -> 0 outbound/extra SOUP)
struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_len = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t n) noexcept {
        total_len += uint64_t(n);
        if (buf_len > 0) {
            const size_t take = std::min<size_t>(64 - buf_len, n);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
        while (n >= 64) { compress(p); p += 64; n -= 64; }
        if (n > 0) { std::memcpy(buf, p, n); buf_len = n; }
    }

    std::string final_hex() noexcept {
        const uint64_t bits = total_len * 8ULL;
        const uint8_t pad80 = 0x80u;
        update(&pad80, 1);
        uint8_t zero[64]{};
        if (buf_len > 56) { update(zero, 64 - buf_len); }
        update(zero, 56 - buf_len);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = uint8_t((bits >> (56 - i * 8)) & 0xFFu);
        update(len_be, 8);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[size_t(i * 8 + j)] = kHex[(h[i] >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

void pread_exact_fd(int fd, void* dst, uint64_t nbytes, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < nbytes) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(nbytes - done, 64ULL * 1024ULL * 1024ULL));
        const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            throw std::runtime_error(std::string("pread() failed/EOF: ") + std::strerror(errno));
        }
        done += static_cast<uint64_t>(r);
    }
}

std::string sha256_file_payload(const std::string& path, uint64_t skip_bytes, uint64_t expected_len) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open for SHA-256 verify: " + path);
    Sha256Ctx ctx;
    std::vector<uint8_t> buf(16ULL * 1024ULL * 1024ULL);
    uint64_t pos = skip_bytes;
    uint64_t rem = expected_len;
    while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        pread_exact_fd(fd, buf.data(), chunk, pos);
        ctx.update(buf.data(), chunk);
#ifdef POSIX_FADV_DONTNEED
        (void)::posix_fadvise(fd, static_cast<off_t>(pos), static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
#endif
        pos += chunk;
        rem -= chunk;
    }
    ::close(fd);
    return ctx.final_hex();
}

struct OutTensorSpec {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t nbytes = 0;
};

std::string build_8192_header(
    const std::vector<OutTensorSpec>& tensors,
    const std::string& extra_meta_kv,
    uint64_t& out_hdr_total)
{
    std::ostringstream js;
    js << "{\"__metadata__\":{\"format\":\"pt\",\"dma_align\":\"8192\"";
    if (!extra_meta_kv.empty()) js << "," << extra_meta_kv;
    js << "}";
    uint64_t off = 0;
    for (const auto& t : tensors) {
        const uint64_t end_off = off + t.nbytes;
        js << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i > 0) js << ",";
            js << t.shape[i];
        }
        js << "],\"data_offsets\":[" << off << "," << end_off << "]}";
        off = end_off;
    }
    js << "}";
    std::string body = js.str();
    uint64_t target_json = kAlignBytes - 8ULL;
    while (body.size() > target_json) target_json += kPageBytes;
    body.append(static_cast<size_t>(target_json - body.size()), ' ');

    std::string hdr(static_cast<size_t>(8ULL + target_json), '\0');
    const uint64_t le_len = target_json;
    std::memcpy(&hdr[0], &le_len, 8);
    std::memcpy(&hdr[8], body.data(), body.size());
    out_hdr_total = 8ULL + target_json;
    return hdr;
}

void write_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, std::min<size_t>(n - done, 64ULL * 1024ULL * 1024ULL));
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            throw std::runtime_error(std::string("write() failed: ") + std::strerror(errno));
        }
        done += static_cast<size_t>(w);
    }
}

void copy_range_fd(int in_fd, uint64_t in_off, uint64_t nbytes, int out_fd) {
    constexpr size_t kBuf = 16ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> buf(kBuf);
    uint64_t rem = nbytes;
    uint64_t pos = in_off;
    while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, kBuf));
        size_t got = 0;
        while (got < chunk) {
            const ssize_t r = ::pread(in_fd, buf.data() + got, chunk - got, static_cast<off_t>(pos + got));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                throw std::runtime_error("pread() unexpected EOF or error");
            }
            got += static_cast<size_t>(r);
        }
        write_all_fd(out_fd, buf.data(), chunk);
        pos += chunk;
        rem -= chunk;
    }
}

int cmd_align_expert_layer(const std::string& in_path, const std::string& out_path,
                           const std::string& prefix, uint64_t num_experts)
{
    dsv41::SafetensorsMmap st(in_path);
    const auto& t_w1 = st.at("hlut4.w1_tiles");
    const auto& t_w3 = st.at("hlut4.w3_tiles");
    const auto& t_w2 = st.at("hlut4.w2_tiles");
    const auto& t_sh = st.at("wht.signs_h");
    const auto& t_si = st.at("wht.signs_i");
    const auto& t_lv = st.at("hlut4.levels");

    const uint64_t exp_bytes = num_experts * 3ULL * 11520ULL * 528ULL;
    if (t_w1.byte_size() + t_w3.byte_size() + t_w2.byte_size() != exp_bytes) {
        throw std::runtime_error("Unexpected HLUT4 expert byte count in " + in_path);
    }

    std::vector<OutTensorSpec> specs = {
        {prefix + ".ffn.experts.hlut4_tiles", "U8",  {num_experts, 3ULL, 11520ULL, 528ULL}, exp_bytes},
        {prefix + ".ffn.experts.wht_signs_h", "U64", {80ULL}, t_sh.byte_size()},
        {prefix + ".ffn.experts.wht_signs_i", "U64", {36ULL}, t_si.byte_size()},
        {prefix + ".ffn.experts.hlut4_levels","F32", {8ULL},  t_lv.byte_size()},
    };
    uint64_t hdr_total = 0;
    const std::string hdr = build_8192_header(specs, "\"quant_method\":\"wht128_hlut4\",\"bits\":\"4\"", hdr_total);

    if (fs::path(out_path).has_parent_path()) fs::create_directories(fs::path(out_path).parent_path());
    const std::string tmp_path = out_path + ".tmp";
    int out_fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) throw std::runtime_error("Cannot create " + tmp_path);

    write_all_fd(out_fd, hdr.data(), hdr.size());
    write_all_fd(out_fd, st.tensor_bytes("hlut4.w1_tiles"), t_w1.byte_size());
    write_all_fd(out_fd, st.tensor_bytes("hlut4.w3_tiles"), t_w3.byte_size());
    write_all_fd(out_fd, st.tensor_bytes("hlut4.w2_tiles"), t_w2.byte_size());
    write_all_fd(out_fd, st.tensor_bytes("wht.signs_h"),    t_sh.byte_size());
    write_all_fd(out_fd, st.tensor_bytes("wht.signs_i"),    t_si.byte_size());
    write_all_fd(out_fd, st.tensor_bytes("hlut4.levels"),   t_lv.byte_size());
    ::close(out_fd);
    fs::rename(tmp_path, out_path);

    std::printf("[HUB-ALIGN] %s -> %s (hdr=%llu B, payload=%llu B)\n",
                in_path.c_str(), out_path.c_str(),
                static_cast<unsigned long long>(hdr_total),
                static_cast<unsigned long long>(exp_bytes + t_sh.byte_size() + t_si.byte_size() + t_lv.byte_size()));
    return 0;
}

int cmd_align_generic(const std::string& in_path, const std::string& out_path, const std::string& name_prefix) {
    dsv41::SafetensorsMmap st(in_path);
    std::vector<std::string> names;
    names.reserve(st.entries().size());
    for (const auto& kv : st.entries()) names.push_back(kv.first);
    std::sort(names.begin(), names.end(), [&](const std::string& a, const std::string& b) {
        return st.at(a).begin_offset < st.at(b).begin_offset;
    });

    std::vector<OutTensorSpec> specs;
    specs.reserve(names.size());
    for (const auto& nm : names) {
        const auto& t = st.at(nm);
        std::vector<uint64_t> shp(t.shape.begin(), t.shape.end());
        const std::string out_nm = name_prefix.empty() ? nm : (name_prefix + "." + nm);
        specs.push_back({out_nm, t.dtype, std::move(shp), t.byte_size()});
    }
    uint64_t hdr_total = 0;
    const std::string hdr = build_8192_header(specs, "\"lossless_repack\":\"true\"", hdr_total);

    if (fs::path(out_path).has_parent_path()) fs::create_directories(fs::path(out_path).parent_path());
    const std::string tmp_path = out_path + ".tmp";
    int out_fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) throw std::runtime_error("Cannot create " + tmp_path);

    write_all_fd(out_fd, hdr.data(), hdr.size());
    for (const auto& nm : names) {
        const auto& t = st.at(nm);
        write_all_fd(out_fd, st.tensor_bytes(nm), t.byte_size());
    }
    ::close(out_fd);
    fs::rename(tmp_path, out_path);
    return 0;
}

int cmd_shard_engram(const std::string& in_path, const std::string& out_dir,
                     int layer_id, int num_shards, int only_shard)
{
    dsv41::SafetensorsMmap st(in_path);
    int in_fd = ::open(in_path.c_str(), O_RDONLY);
    if (in_fd < 0) throw std::runtime_error("Cannot open " + in_path);

    std::vector<std::string> names;
    for (const auto& kv : st.entries()) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    if (names.empty()) throw std::runtime_error("No tensors in " + in_path);

    uint64_t total_rows = 0;
    for (const auto& nm : names) {
        const auto& t = st.at(nm);
        if (t.shape.size() < 2) throw std::runtime_error("Expected 2D Engram tensor: " + nm);
        if (total_rows == 0) total_rows = static_cast<uint64_t>(t.shape[0]);
        else if (static_cast<uint64_t>(t.shape[0]) != total_rows) {
            throw std::runtime_error("Mismatched Engram row count across tensors in " + in_path);
        }
    }

    fs::create_directories(out_dir);
    const uint64_t data_base = st.data_base();
    for (int s = 0; s < num_shards; ++s) {
        if (only_shard >= 0 && s != only_shard) continue;
        const uint64_t r0 = (total_rows * uint64_t(s)) / uint64_t(num_shards);
        const uint64_t r1 = (total_rows * uint64_t(s + 1)) / uint64_t(num_shards);
        const uint64_t nr = r1 - r0;

        char fname[128];
        std::snprintf(fname, sizeof(fname), "engram_l%02d_blk_%d.safetensors", layer_id, s);
        const std::string out_path = out_dir + "/" + fname;
        const std::string tmp_path = out_path + ".tmp";

        std::vector<OutTensorSpec> specs;
        struct SliceCopy { uint64_t file_off; uint64_t nbytes; };
        std::vector<SliceCopy> copies;
        uint64_t shard_payload = 0;
        for (const auto& nm : names) {
            const auto& t = st.at(nm);
            const uint64_t row_bytes = t.byte_size() / total_rows;
            std::vector<uint64_t> shp(t.shape.begin(), t.shape.end());
            shp[0] = nr;
            char sname[256];
            std::snprintf(sname, sizeof(sname), "%s.shard_%02d", nm.c_str(), s);
            specs.push_back(OutTensorSpec{sname, t.dtype, std::move(shp), nr * row_bytes});
            copies.push_back(SliceCopy{data_base + t.begin_offset + r0 * row_bytes, nr * row_bytes});
            shard_payload += nr * row_bytes;
        }
        uint64_t hdr_total = 0;
        const std::string meta = "\"engram_layer\":\"" + std::to_string(layer_id) +
                                 "\",\"row_start\":\"" + std::to_string(r0) +
                                 "\",\"row_end\":\"" + std::to_string(r1) +
                                 "\",\"total_rows\":\"" + std::to_string(total_rows) + "\"";
        const std::string hdr = build_8192_header(specs, meta, hdr_total);

        int out_fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out_fd < 0) throw std::runtime_error("Cannot create " + tmp_path);
        write_all_fd(out_fd, hdr.data(), hdr.size());
        for (const auto& cp : copies) {
            copy_range_fd(in_fd, cp.file_off, cp.nbytes, out_fd);
        }
        ::close(out_fd);
        fs::rename(tmp_path, out_path);
        std::printf("[HUB-ENGRAM] %s (rows [%llu, %llu), %.2f GiB, hdr=%llu B)\n",
                    fname, static_cast<unsigned long long>(r0), static_cast<unsigned long long>(r1),
                    double(hdr_total + shard_payload) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<unsigned long long>(hdr_total));
        std::fflush(stdout);
    }
    ::close(in_fd);
    return 0;
}

int cmd_build_index(const std::string& hub_dir, uint32_t quant_bits) {
    std::vector<fs::path> shards;
    for (const auto& ent : fs::recursive_directory_iterator(hub_dir)) {
        if (!ent.is_regular_file()) continue;
        if (ent.path().extension() == ".safetensors") {
            shards.push_back(ent.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) throw std::runtime_error("No .safetensors shards found under " + hub_dir);

    uint64_t total_size = 0;
    uint64_t total_logical_params = 0;
    std::map<std::string, std::string> weight_map;

    for (const auto& p : shards) {
        const std::string rel = fs::relative(p, hub_dir).generic_string();
        dsv41::SafetensorsMmap st(p.string());
        const uint64_t hdr_bytes = st.data_base();
        if (hdr_bytes < kAlignBytes || (hdr_bytes % kPageBytes) != 0ULL) {
            throw std::runtime_error("Shard not 8,192B DMA-aligned (" + std::to_string(hdr_bytes) + " B): " + rel);
        }
        total_size += fs::file_size(p);
        for (const auto& kv : st.entries()) {
            const auto& t = kv.second;
            uint64_t numel = 1;
            for (int64_t d : t.shape) numel *= static_cast<uint64_t>(d);
            const uint64_t mult = (t.dtype == "U8" && quant_bits == 4U && kv.first.find("hlut4_tiles") != std::string::npos) ? 2ULL : 1ULL;
            total_logical_params += numel * mult;
            weight_map[kv.first] = rel;
        }
    }

    const std::string idx_path = hub_dir + "/model.safetensors.index.json";
    std::ofstream out(idx_path, std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot write " + idx_path);
    out << "{\n  \"metadata\": {\n"
        << "    \"total_parameters\": \"" << total_logical_params << "\",\n"
        << "    \"total_size\": " << total_size << ",\n"
        << "    \"shard_count\": " << shards.size() << ",\n"
        << "    \"dma_header_align_bytes\": 8192\n"
        << "  },\n  \"weight_map\": {\n";
    size_t idx = 0;
    for (const auto& kv : weight_map) {
        out << "    \"" << kv.first << "\": \"" << kv.second << "\"";
        if (++idx < weight_map.size()) out << ",";
        out << "\n";
    }
    out << "  }\n}\n";
    out.close();

    std::printf("[HUB-INDEX] PASS %s | shards=%zu total_bytes=%llu logical_params=%llu (8,192B DMA verified)\n",
                idx_path.c_str(), shards.size(),
                static_cast<unsigned long long>(total_size),
                static_cast<unsigned long long>(total_logical_params));
    return 0;
}

int cmd_record_ledger(const std::string& ledger_path, const std::string& rel_path, const std::string& file_path) {
    dsv41::SafetensorsMmap st(file_path);
    const uint64_t hdr_bytes = st.data_base();
    if (hdr_bytes < kAlignBytes || (hdr_bytes % kPageBytes) != 0ULL) {
        throw std::runtime_error("Shard not 8,192B DMA-aligned (" + std::to_string(hdr_bytes) + " B): " + rel_path);
    }
    const uint64_t fsz = fs::file_size(file_path);
    std::ofstream out(ledger_path, std::ios::app);
    if (!out) throw std::runtime_error("Cannot append ledger: " + ledger_path);
    out << "SHARD\t" << rel_path << "\t" << fsz << "\t" << hdr_bytes << "\n";
    for (const auto& kv : st.entries()) {
        const auto& t = kv.second;
        uint64_t numel = 1;
        for (int64_t d : t.shape) numel *= static_cast<uint64_t>(d);
        out << "TENSOR\t" << kv.first << "\t" << rel_path << "\t" << t.dtype << "\t" << numel << "\n";
    }
    out.close();
    std::printf("[HUB-LEDGER] Recorded %s (%llu B, hdr=%llu B, tensors=%zu)\n",
                rel_path.c_str(), static_cast<unsigned long long>(fsz),
                static_cast<unsigned long long>(hdr_bytes), st.entries().size());
    return 0;
}

int cmd_build_index_from_ledger(const std::string& ledger_path, const std::string& idx_path, uint32_t quant_bits) {
    std::ifstream ifs(ledger_path);
    if (!ifs) throw std::runtime_error("Cannot open ledger: " + ledger_path);

    std::map<std::string, uint64_t> shard_sizes;
    std::map<std::string, std::string> weight_map;
    std::map<std::string, uint64_t> tensor_logical_params;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string kind;
        if (!std::getline(iss, kind, '\t')) continue;
        if (kind == "SHARD") {
            std::string rel, sz_s, hdr_s;
            if (std::getline(iss, rel, '\t') && std::getline(iss, sz_s, '\t') && std::getline(iss, hdr_s, '\t')) {
                shard_sizes[rel] = std::strtoull(sz_s.c_str(), nullptr, 10);
            }
        } else if (kind == "TENSOR") {
            std::string tname, rel, dtype, numel_s;
            if (std::getline(iss, tname, '\t') && std::getline(iss, rel, '\t') &&
                std::getline(iss, dtype, '\t') && std::getline(iss, numel_s, '\t')) {
                const uint64_t numel = std::strtoull(numel_s.c_str(), nullptr, 10);
                const uint64_t mult = (dtype == "U8" && quant_bits == 4U && tname.find("hlut4_tiles") != std::string::npos) ? 2ULL : 1ULL;
                weight_map[tname] = rel;
                tensor_logical_params[tname] = numel * mult;
            }
        }
    }
    if (shard_sizes.empty() || weight_map.empty()) {
        throw std::runtime_error("Empty ledger: " + ledger_path);
    }

    uint64_t total_size = 0;
    for (const auto& kv : shard_sizes) total_size += kv.second;
    uint64_t total_logical_params = 0;
    for (const auto& kv : tensor_logical_params) total_logical_params += kv.second;

    std::ofstream out(idx_path, std::ios::trunc);
    if (!out) throw std::runtime_error("Cannot write " + idx_path);
    out << "{\n  \"metadata\": {\n"
        << "    \"total_parameters\": \"" << total_logical_params << "\",\n"
        << "    \"total_size\": " << total_size << ",\n"
        << "    \"shard_count\": " << shard_sizes.size() << ",\n"
        << "    \"dma_header_align_bytes\": 8192\n"
        << "  },\n  \"weight_map\": {\n";
    size_t idx = 0;
    for (const auto& kv : weight_map) {
        out << "    \"" << kv.first << "\": \"" << kv.second << "\"";
        if (++idx < weight_map.size()) out << ",";
        out << "\n";
    }
    out << "  }\n}\n";
    out.close();

    std::printf("[HUB-INDEX-LEDGER] PASS %s | shards=%zu tensors=%zu total_bytes=%llu logical_params=%llu\n",
                idx_path.c_str(), shard_sizes.size(), weight_map.size(),
                static_cast<unsigned long long>(total_size),
                static_cast<unsigned long long>(total_logical_params));
    return 0;
}

int cmd_emit_hf_config(const std::string& in_cfg, const std::string& out_cfg) {
    std::ifstream ifs(in_cfg, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open config: " + in_cfg);
    std::string s((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const std::string key = "\"quantization_config\"";
    const size_t kpos = s.find(key);
    if (kpos == std::string::npos) throw std::runtime_error("No quantization_config in " + in_cfg);
    const size_t ob = s.find('{', kpos);
    if (ob == std::string::npos) throw std::runtime_error("Malformed quantization_config");
    int depth = 0;
    size_t cb = ob;
    for (; cb < s.size(); ++cb) {
        if (s[cb] == '{') ++depth;
        else if (s[cb] == '}') {
            if (--depth == 0) break;
        }
    }
    if (cb >= s.size()) throw std::runtime_error("Unclosed quantization_config");
    const std::string replacement =
        "\"quantization_config\": {\n"
        "    \"quant_method\": \"wht128_hlut4\",\n"
        "    \"bits\": 4\n"
        "  }";
    s.replace(kpos, (cb - kpos) + 1U, replacement);
    std::ofstream ofs(out_cfg, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot write " + out_cfg);
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
    ofs.close();
    std::printf("[HUB-CONFIG] Emitted %s (quant_method=wht128_hlut4, bits=4)\n", out_cfg.c_str());
    return 0;
}

// Zero-extra-disk reverse-slice Engram converter (~48 KiB peak extra NVMe across 94.56 GiB -> 6 x ~15.76 GiB).
// 1. Loads small scale tensor (~2.86 GiB) into RAM and truncates it off if trailing.
// 2. Steps backward s = (num_shards - 1) .. 0:
//      a) Reads trailing ~15.26 GiB weight row block into RAM and hashes (weight || scale) in RAM.
//      b) Immediately ftruncate()s raw source file shorter BEFORE writing output shard (frees ~15.26 GiB first).
//      c) Writes 8,192 B DMA-aligned engram_l{01,14}_blk_{s}.safetensors, fsync()s, and verifies on-disk payload SHA-256.
// 3. Unlinks residual empty/tiny source file after blk_0 passes cryptographic SHA-256 verification.
int cmd_reverse_slice_engram(const std::string& in_path, const std::string& out_dir,
                             int layer_id, int num_shards)
{
    if (num_shards <= 0 || num_shards > 64) {
        throw std::runtime_error("Invalid num_shards for reverse-slice: " + std::to_string(num_shards));
    }
    struct TInfo {
        std::string name;
        std::string dtype;
        std::vector<uint64_t> shape;
        uint64_t begin_off = 0;
        uint64_t end_off = 0;
        uint64_t nbytes = 0;
    };
    uint64_t data_base = 0;
    TInfo w_info{}, s_info{};
    {
        // Parse header & immediately close mmap BEFORE any ftruncate()!
        dsv41::SafetensorsMmap st(in_path);
        data_base = st.data_base();
        std::vector<TInfo> found;
        const std::string want_w = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
        const std::string want_s = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
        for (const auto& kv : st.entries()) {
            const auto& t = kv.second;
            if (kv.first != want_w && kv.first != want_s) continue;
            if (t.shape.size() < 2) throw std::runtime_error("Expected 2D Engram tensor: " + kv.first);
            TInfo ti;
            ti.name = kv.first;
            ti.dtype = t.dtype;
            ti.shape.assign(t.shape.begin(), t.shape.end());
            ti.begin_off = t.begin_offset;
            ti.end_off = t.end_offset;
            ti.nbytes = t.byte_size();
            found.push_back(std::move(ti));
        }
        if (found.size() != 2U) {
            throw std::runtime_error("Expected " + want_w + " and " + want_s + " in Engram shard: " + in_path);
        }
        if (found[0].nbytes >= found[1].nbytes) {
            w_info = found[0];
            s_info = found[1];
        } else {
            w_info = found[1];
            s_info = found[0];
        }
        if (w_info.shape[0] != s_info.shape[0]) {
            throw std::runtime_error("Mismatched Engram row counts between weight and scale");
        }
    }

    const uint64_t total_rows = w_info.shape[0];
    const uint64_t w_row_bytes = w_info.nbytes / total_rows;
    const uint64_t s_row_bytes = s_info.nbytes / total_rows;
    const uint64_t w_file_base = data_base + w_info.begin_off;
    const uint64_t s_file_base = data_base + s_info.begin_off;

    fs::create_directories(out_dir);
    int in_fd = ::open(in_path.c_str(), O_RDWR);
    if (in_fd < 0) throw std::runtime_error("Cannot open RW for reverse-slice: " + in_path);

    // 1. Load entire scale tensor (~2.86 GiB) into RAM; if scale sits AFTER weight, free its NVMe space immediately!
    std::printf("[REV-SLICE] Loading scale tensor %s (%.2f GiB) into RAM...\n",
                s_info.name.c_str(), double(s_info.nbytes) / 1073741824.0);
    std::fflush(stdout);
    std::vector<uint8_t> scale_ram(static_cast<size_t>(s_info.nbytes));
    pread_exact_fd(in_fd, scale_ram.data(), s_info.nbytes, s_file_base);
    if (s_info.begin_off >= w_info.end_off) {
        if (::ftruncate(in_fd, static_cast<off_t>(data_base + w_info.end_off)) != 0) {
            ::close(in_fd);
            throw std::runtime_error(std::string("ftruncate(scale) failed: ") + std::strerror(errno));
        }
        std::printf("[REV-SLICE] Truncated trailing scale region immediately (+%.2f GiB NVMe freed)\n",
                    double(s_info.nbytes) / 1073741824.0);
        std::fflush(stdout);
    }

    // 2. Reverse-slice weight rows from blk_(num_shards-1) down to blk_0 with ftruncate BEFORE every write!
    for (int s = num_shards - 1; s >= 0; --s) {
        const uint64_t r0 = (total_rows * uint64_t(s)) / uint64_t(num_shards);
        const uint64_t r1 = (total_rows * uint64_t(s + 1)) / uint64_t(num_shards);
        const uint64_t nr = r1 - r0;
        const uint64_t w_slice_bytes = nr * w_row_bytes;
        const uint64_t s_slice_bytes = nr * s_row_bytes;

        std::vector<uint8_t> w_ram(static_cast<size_t>(w_slice_bytes));
        pread_exact_fd(in_fd, w_ram.data(), w_slice_bytes, w_file_base + r0 * w_row_bytes);

        Sha256Ctx ram_sha;
        ram_sha.update(w_ram.data(), w_ram.size());
        ram_sha.update(scale_ram.data() + static_cast<size_t>(r0 * s_row_bytes), static_cast<size_t>(s_slice_bytes));
        const std::string expected_sha = ram_sha.final_hex();

        // Shrink source file BEFORE writing output shard so peak extra NVMe is ~48 KiB!
        const uint64_t new_in_len = w_file_base + r0 * w_row_bytes;
        if (::ftruncate(in_fd, static_cast<off_t>(new_in_len)) != 0) {
            ::close(in_fd);
            throw std::runtime_error(std::string("ftruncate(weight) failed: ") + std::strerror(errno));
        }

        char fname[128];
        std::snprintf(fname, sizeof(fname), "engram_l%02d_blk_%d.safetensors", layer_id, s);
        const std::string out_path = out_dir + "/" + fname;

        char wn[256], sn[256];
        std::snprintf(wn, sizeof(wn), "%s.shard_%02d", w_info.name.c_str(), s);
        std::snprintf(sn, sizeof(sn), "%s.shard_%02d", s_info.name.c_str(), s);
        std::vector<uint64_t> w_shp = w_info.shape; w_shp[0] = nr;
        std::vector<uint64_t> s_shp = s_info.shape; s_shp[0] = nr;
        std::vector<OutTensorSpec> specs = {
            {wn, w_info.dtype, std::move(w_shp), w_slice_bytes},
            {sn, s_info.dtype, std::move(s_shp), s_slice_bytes},
        };
        uint64_t hdr_total = 0;
        const std::string meta = "\"engram_layer\":\"" + std::to_string(layer_id) +
                                 "\",\"row_start\":\"" + std::to_string(r0) +
                                 "\",\"row_end\":\"" + std::to_string(r1) +
                                 "\",\"total_rows\":\"" + std::to_string(total_rows) + "\"";
        const std::string hdr = build_8192_header(specs, meta, hdr_total);

        int out_fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (out_fd < 0) {
            ::close(in_fd);
            throw std::runtime_error("Cannot create " + out_path);
        }
        write_all_fd(out_fd, hdr.data(), hdr.size());
        write_all_fd(out_fd, w_ram.data(), w_ram.size());
        write_all_fd(out_fd, scale_ram.data() + static_cast<size_t>(r0 * s_row_bytes), static_cast<size_t>(s_slice_bytes));
        if (::fsync(out_fd) != 0) {
            ::close(out_fd);
            ::close(in_fd);
            throw std::runtime_error("fsync() failed on " + out_path);
        }
        ::close(out_fd);
        w_ram.clear();
        w_ram.shrink_to_fit();

        const std::string disk_sha = sha256_file_payload(out_path, hdr_total, w_slice_bytes + s_slice_bytes);
        if (disk_sha != expected_sha) {
            ::close(in_fd);
            throw std::runtime_error("SHA-256 mismatch after writing " + out_path +
                                     " (expected=" + expected_sha + " got=" + disk_sha + ")");
        }
        std::printf("[REV-SLICE] PASS %s (rows [%llu,%llu), %.2f GiB, hdr=%llu B, payload_sha256=%s...)\n",
                    fname, static_cast<unsigned long long>(r0), static_cast<unsigned long long>(r1),
                    double(hdr_total + w_slice_bytes + s_slice_bytes) / 1073741824.0,
                    static_cast<unsigned long long>(hdr_total), disk_sha.substr(0, 16).c_str());
        std::fflush(stdout);
    }

    ::close(in_fd);
    fs::remove(in_path);
    std::printf("[REV-SLICE] DONE layer=%d (%d standalone 8,192 B shards verified, source %s unlinked)\n",
                layer_id, num_shards, in_path.c_str());
    return 0;
}

int cmd_self_test_reverse_slice() {
    const std::string td = "/dev/shm/w11_revslice_selftest_" + std::to_string(::getpid());
    fs::create_directories(td);
    const std::string src = td + "/mock_engram.safetensors";
    constexpr uint64_t kRows = 600ULL;
    std::vector<uint8_t> w_orig(kRows * 256ULL), s_orig(kRows * 8ULL);
    for (size_t i = 0; i < w_orig.size(); ++i) w_orig[i] = uint8_t((i * 131u + 17u) & 0xFFu);
    for (size_t i = 0; i < s_orig.size(); ++i) s_orig[i] = uint8_t((i * 73u + 5u) & 0xFFu);

    // Test both orderings: scale BEFORE weight AND weight BEFORE scale
    for (int order = 0; order < 2; ++order) {
        std::vector<OutTensorSpec> specs;
        if (order == 0) {
            specs = {{"layers.1.engram.embed.weight", "F8_E4M3", {kRows, 256ULL}, w_orig.size()},
                     {"layers.1.engram.embed.scale",  "U8",      {kRows, 8ULL},   s_orig.size()}};
        } else {
            specs = {{"layers.1.engram.embed.scale",  "U8",      {kRows, 8ULL},   s_orig.size()},
                     {"layers.1.engram.embed.weight", "F8_E4M3", {kRows, 256ULL}, w_orig.size()}};
        }
        uint64_t hdr_tot = 0;
        const std::string hdr = build_8192_header(specs, "\"test\":\"1\"", hdr_tot);
        int fd = ::open(src.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        write_all_fd(fd, hdr.data(), hdr.size());
        if (order == 0) { write_all_fd(fd, w_orig.data(), w_orig.size()); write_all_fd(fd, s_orig.data(), s_orig.size()); }
        else            { write_all_fd(fd, s_orig.data(), s_orig.size()); write_all_fd(fd, w_orig.data(), w_orig.size()); }
        ::close(fd);

        const std::string outd = td + "/out_" + std::to_string(order);
        cmd_reverse_slice_engram(src, outd, 1, 6);
        if (fs::exists(src)) throw std::runtime_error("Source file was not unlinked");
        for (int s = 0; s < 6; ++s) {
            char fn[128];
            std::snprintf(fn, sizeof(fn), "%s/engram_l01_blk_%d.safetensors", outd.c_str(), s);
            dsv41::SafetensorsMmap st(fn);
            if (st.data_base() != 8192ULL) throw std::runtime_error("Bad header align");
            char wn[128], sn[128];
            std::snprintf(wn, sizeof(wn), "layers.1.engram.embed.weight.shard_%02d", s);
            std::snprintf(sn, sizeof(sn), "layers.1.engram.embed.scale.shard_%02d", s);
            const uint64_t r0 = (kRows * uint64_t(s)) / 6ULL;
            const uint64_t r1 = (kRows * uint64_t(s + 1)) / 6ULL;
            if (std::memcmp(st.tensor_bytes(wn), w_orig.data() + r0 * 256ULL, (r1 - r0) * 256ULL) != 0)
                throw std::runtime_error("Weight mismatch");
            if (std::memcmp(st.tensor_bytes(sn), s_orig.data() + r0 * 8ULL, (r1 - r0) * 8ULL) != 0)
                throw std::runtime_error("Scale mismatch");
        }
    }
    fs::remove_all(td);
    std::printf("[REV-SLICE-SELF-TEST] PASS (both weight-first & scale-first orderings bit-exact, 8,192 B aligned, ftruncate verified)\n");
    return 0;
}

int cmd_align_router_perm(const std::string& in_bin, const std::string& out_sf) {
    std::ifstream in(in_bin, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + in_bin);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    constexpr uint64_t kExpected = 40ULL * 384ULL * sizeof(uint16_t);
    if (raw.size() != kExpected) {
        throw std::runtime_error("router_perm.bin size mismatch: got " + std::to_string(raw.size()) +
                                 " expected " + std::to_string(kExpected));
    }
    std::vector<OutTensorSpec> specs = {
        OutTensorSpec{"router.expert_perm", "U16", {40ULL, 384ULL}, kExpected},
    };
    uint64_t hdr_total = 0;
    const std::string hdr = build_8192_header(specs, "\"format\":\"wht128_hlut4_router_perm\"", hdr_total);
    const std::string tmp = out_sf + ".tmp";
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("Cannot create " + tmp);
    write_all_fd(fd, hdr.data(), hdr.size());
    write_all_fd(fd, raw.data(), raw.size());
    ::fsync(fd);
    ::close(fd);
    fs::rename(tmp, out_sf);
    std::printf("[HUB-ALIGN] router_perm.safetensors (40x384 U16, hdr=%llu B)\n",
                static_cast<unsigned long long>(hdr_total));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::fprintf(stderr, "Usage: %s --align-expert <in> <out> <prefix> <num_exp> | --align-generic <in> <out> [prefix] | --align-router-perm <in.bin> <out.safetensors> | --shard-engram <in> <out_dir> <layer_id> <num_shards> [only_shard] | --reverse-slice-engram <in> <out_dir> <layer_id> <num_shards> | --self-test-reverse-slice | --build-index <hub_dir> [quant_bits] | --record-ledger <ledger> <rel> <file> | --build-index-from-ledger <ledger> <out_idx> [quant_bits] | --emit-hf-config <in_cfg> <out_cfg>\n", argv[0]);
            return 1;
        }
        const std::string mode(argv[1]);
        if (mode == "--align-expert" && argc >= 6) {
            return cmd_align_expert_layer(argv[2], argv[3], argv[4], std::strtoull(argv[5], nullptr, 10));
        } else if (mode == "--align-generic" && argc >= 4) {
            const std::string pfx = (argc >= 5) ? argv[4] : "";
            return cmd_align_generic(argv[2], argv[3], pfx);
        } else if (mode == "--align-router-perm" && argc >= 4) {
            return cmd_align_router_perm(argv[2], argv[3]);
        } else if (mode == "--shard-engram" && argc >= 6) {
            const int only = (argc >= 7) ? std::atoi(argv[6]) : -1;
            return cmd_shard_engram(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), only);
        } else if (mode == "--reverse-slice-engram" && argc >= 6) {
            return cmd_reverse_slice_engram(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]));
        } else if (mode == "--self-test-reverse-slice") {
            return cmd_self_test_reverse_slice();
        } else if (mode == "--build-index" && argc >= 3) {
            const uint32_t qb = (argc >= 4) ? static_cast<uint32_t>(std::stoul(argv[3])) : 4U;
            return cmd_build_index(argv[2], qb);
        } else if (mode == "--record-ledger" && argc >= 5) {
            return cmd_record_ledger(argv[2], argv[3], argv[4]);
        } else if (mode == "--build-index-from-ledger" && argc >= 4) {
            const uint32_t qb = (argc >= 5) ? static_cast<uint32_t>(std::stoul(argv[4])) : 4U;
            return cmd_build_index_from_ledger(argv[2], argv[3], qb);
        } else if (mode == "--emit-hf-config" && argc >= 4) {
            return cmd_emit_hf_config(argv[2], argv[3]);
        }
        throw std::runtime_error("Unknown mode or missing args: " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[HUB-ALIGN] ERROR: %s\n", e.what());
        return 1;
    }
}
