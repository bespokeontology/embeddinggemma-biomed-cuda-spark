// SPDX-License-Identifier: Apache-2.0
// Host runtime implementation: safetensors metadata parsing, geometry checks, POSIX_FADV_DONTNEED
// streaming, 180-minute Spot teardown watchdog, and memory accounting.
#include "eg_spark_runtime.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace eg {
namespace {

// ---------------------------------------------------------------------------
// Minimal strict JSON reader (safetensors header: object of objects + metadata)
// ---------------------------------------------------------------------------
struct JValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JValue> arr;
    std::vector<std::pair<std::string, JValue>> obj;

    const JValue* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JsonReader {
public:
    explicit JsonReader(const std::string& src) : s_(src) {}

    JValue parse() {
        ws();
        JValue v = value();
        ws();
        if (p_ != s_.size()) fail("trailing bytes after JSON value");
        return v;
    }

private:
    [[noreturn]] void fail(const char* msg) const {
        throw std::runtime_error(std::string("safetensors_json: ") + msg + " at byte " +
                                 std::to_string(p_));
    }

    void ws() {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++p_;
            } else {
                break;
            }
        }
    }

    void expect(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s_.compare(p_, n, lit) != 0) fail("unexpected literal");
        p_ += n;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t hex4() {
        if (p_ + 4u > s_.size()) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else fail("bad hex digit in \\u escape");
            v = (v << 4) | d;
        }
        return v;
    }

    std::string string() {
        if (p_ >= s_.size() || s_[p_] != '"') fail("expected string");
        ++p_;
        std::string out;
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= s_.size()) fail("truncated escape");
            const char e = s_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (p_ + 2u <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                            p_ += 2;
                            const uint32_t lo = hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            }
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unsupported escape");
            }
        }
        fail("unterminated string");
    }

    JValue number() {
        const char* start = s_.c_str() + p_;
        char* endp = nullptr;
        const double v = std::strtod(start, &endp);
        if (endp == start) fail("bad number");
        p_ = static_cast<size_t>(endp - s_.c_str());
        JValue out;
        out.type = JValue::Type::Number;
        out.num = v;
        return out;
    }

    JValue value() {
        ws();
        if (p_ >= s_.size()) fail("unexpected end of input");
        const char c = s_[p_];
        if (c == '{') return object();
        if (c == '[') return array();
        if (c == '"') {
            JValue v;
            v.type = JValue::Type::String;
            v.str = string();
            return v;
        }
        if (c == 't') {
            expect("true");
            JValue v;
            v.type = JValue::Type::Bool;
            v.b = true;
            return v;
        }
        if (c == 'f') {
            expect("false");
            JValue v;
            v.type = JValue::Type::Bool;
            v.b = false;
            return v;
        }
        if (c == 'n') {
            expect("null");
            return JValue();
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        fail("unexpected token");
    }

    JValue object() {
        JValue out;
        out.type = JValue::Type::Object;
        ++p_; // '{'
        ws();
        if (p_ < s_.size() && s_[p_] == '}') {
            ++p_;
            return out;
        }
        for (;;) {
            ws();
            std::string key = string();
            ws();
            if (p_ >= s_.size() || s_[p_] != ':') fail("expected ':'");
            ++p_;
            JValue val = value();
            out.obj.emplace_back(std::move(key), std::move(val));
            ws();
            if (p_ >= s_.size()) fail("unterminated object");
            if (s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (s_[p_] == '}') {
                ++p_;
                return out;
            }
            fail("expected ',' or '}'");
        }
    }

    JValue array() {
        JValue out;
        out.type = JValue::Type::Array;
        ++p_; // '['
        ws();
        if (p_ < s_.size() && s_[p_] == ']') {
            ++p_;
            return out;
        }
        for (;;) {
            out.arr.push_back(value());
            ws();
            if (p_ >= s_.size()) fail("unterminated array");
            if (s_[p_] == ',') {
                ++p_;
                continue;
            }
            if (s_[p_] == ']') {
                ++p_;
                return out;
            }
            fail("expected ',' or ']'");
        }
    }

    const std::string& s_;
    size_t p_ = 0;
};

uint64_t as_u64(const JValue& v, const char* what) {
    if (v.type != JValue::Type::Number || !std::isfinite(v.num) || v.num < 0.0 ||
        v.num != std::floor(v.num) || v.num > 9007199254740992.0) {
        throw std::runtime_error(std::string("safetensors_json: invalid unsigned integer for ") + what);
    }
    return static_cast<uint64_t>(v.num);
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

void collect_layer_index(const std::string& name, const char* prefix, std::set<size_t>& out) {
    const size_t plen = std::strlen(prefix);
    if (name.size() <= plen || name.compare(0, plen, prefix) != 0) return;
    size_t p = plen;
    size_t idx = 0;
    bool any = false;
    while (p < name.size() && name[p] != '.') {
        const char c = name[p];
        if (c < '0' || c > '9') return;
        idx = idx * 10u + static_cast<size_t>(c - '0');
        any = true;
        ++p;
    }
    if (any) out.insert(idx);
}

void pread_exact(int fd, uint8_t* dst, size_t bytes, off_t offset, const char* what) {
    size_t got = 0;
    while (got < bytes) {
        const ssize_t n = ::pread(fd, dst + got, bytes - got, offset + static_cast<off_t>(got));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(std::string("pread failed for ") + what + ": " +
                                     std::strerror(errno));
        }
        if (n == 0) {
            throw std::runtime_error(std::string("short read for ") + what);
        }
        got += static_cast<size_t>(n);
    }
}

} // namespace

SafetensorsMetadata parse_safetensors_metadata(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open safetensors: " + path + ": " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("fstat failed: " + path + ": " + err);
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd);
        throw std::runtime_error("safetensors path is not a regular file: " + path);
    }

    SafetensorsMetadata md;
    md.path = path;
    md.file_bytes = static_cast<uint64_t>(st.st_size);

    uint8_t len_le[8] = {};
    if (md.file_bytes < 8u) {
        ::close(fd);
        throw std::runtime_error("safetensors file shorter than 8-byte header length");
    }
    try {
        pread_exact(fd, len_le, 8, 0, "header length");
    } catch (...) {
        ::close(fd);
        throw;
    }
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | uint64_t(len_le[i]);
    constexpr uint64_t kMaxHeaderBytes = 64ULL * 1024ULL * 1024ULL;
    if (header_len < 2u || header_len > kMaxHeaderBytes || header_len > md.file_bytes - 8u) {
        ::close(fd);
        throw std::runtime_error("invalid safetensors header length");
    }
    md.header_bytes = header_len;
    md.data_start = 8u + header_len;
    md.data_bytes = md.file_bytes - md.data_start;

    std::string header;
    header.resize(static_cast<size_t>(header_len));
    try {
        pread_exact(fd, reinterpret_cast<uint8_t*>(&header[0]), static_cast<size_t>(header_len), 8,
                    "header JSON");
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);

    JValue root;
    try {
        root = JsonReader(header).parse();
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("safetensors header parse error: ") + e.what());
    }
    if (root.type != JValue::Type::Object) {
        throw std::runtime_error("safetensors header is not a JSON object");
    }

    std::set<size_t> text_layers;
    std::set<size_t> vision_layers;
    for (const auto& kv : root.obj) {
        const std::string& name = kv.first;
        const JValue& val = kv.second;
        if (name == "__metadata__") {
            if (val.type != JValue::Type::Object) {
                throw std::runtime_error("safetensors __metadata__ is not an object");
            }
            for (const auto& m : val.obj) {
                if (m.second.type != JValue::Type::String) {
                    throw std::runtime_error("safetensors metadata value is not a string: " + m.first);
                }
                md.meta[m.first] = m.second.str;
            }
            continue;
        }
        if (val.type != JValue::Type::Object) {
            throw std::runtime_error("safetensors tensor entry is not an object: " + name);
        }
        const JValue* dtype = val.get("dtype");
        const JValue* shape = val.get("shape");
        const JValue* offsets = val.get("data_offsets");
        if (dtype == nullptr || dtype->type != JValue::Type::String || shape == nullptr ||
            shape->type != JValue::Type::Array || offsets == nullptr ||
            offsets->type != JValue::Type::Array || offsets->arr.size() != 2u) {
            throw std::runtime_error("malformed safetensors tensor entry: " + name);
        }
        SafetensorsTensor t;
        t.name = name;
        t.dtype = dtype->str;
        for (const auto& d : shape->arr) t.shape.push_back(as_u64(d, "shape"));
        t.begin = as_u64(offsets->arr[0], "data_offsets[0]");
        t.end = as_u64(offsets->arr[1], "data_offsets[1]");
        const uint64_t bytes = t.bytes();
        md.tensors.push_back(t);
        md.num_tensors += 1u;

        if (t.dtype == "F32") { md.n_f32 += 1u; md.base_f32 += bytes; }
        else if (t.dtype == "BF16") { md.n_bf16 += 1u; md.base_bf16 += bytes; }
        else if (t.dtype == "I8") { md.n_i8 += 1u; }
        else if (t.dtype == "U8") { md.n_u8 += 1u; }

        if (ends_with(name, ".wht128_q8")) {
            md.q8_payload += bytes;
            md.n_q8 += 1u;
        } else if (ends_with(name, ".wht128_q8_scales")) {
            md.q8_scales += bytes;
        } else if (ends_with(name, ".wht128_hlut6")) {
            md.hlut6_payload += bytes;
            md.n_hlut6 += 1u;
        } else if (ends_with(name, ".wht128_hlut6_scales")) {
            md.hlut6_scales += bytes;
        } else if (ends_with(name, ".wht128_hlut4")) {
            md.hlut4_payload += bytes;
            md.n_hlut4 += 1u;
        } else if (ends_with(name, ".wht128_hlut4_scales")) {
            md.hlut4_scales += bytes;
        } else if (ends_with(name, ".wht128_hlut4_codebook")) {
            md.hlut4_codebook += bytes;
            md.n_codebooks += 1u;
        }
        if (name.find("audio") != std::string::npos) md.has_audio_tensor = true;
        collect_layer_index(name, "blk.", text_layers);
        collect_layer_index(name, "v.blk.", vision_layers);
    }
    md.text_layers = text_layers.size();
    md.vision_layers = vision_layers.size();
    return md;
}

CheckResult verify_checkpoint_geometry(const SafetensorsMetadata& md) {
    CheckResult r;
    auto fail = [&r](const std::string& msg) {
        if (r.ok) {
            r.ok = false;
            r.error = msg;
        }
    };
    using G = GeometryExpectation;

    if (md.file_bytes != G::kFileBytes) {
        fail("file_bytes=" + std::to_string(md.file_bytes) + " expected " +
             std::to_string(G::kFileBytes));
    }
    if (md.header_bytes != G::kHeaderBytes) {
        fail("header_bytes=" + std::to_string(md.header_bytes) + " expected " +
             std::to_string(G::kHeaderBytes));
    }
    if (md.data_start != G::kDataStartBytes) {
        fail("data_start=" + std::to_string(md.data_start) + " expected " +
             std::to_string(G::kDataStartBytes));
    }
    if (!is_dma_aligned(md.data_start, G::kDmaAlignmentBytes)) {
        fail("data_start is not 8192-byte DMA aligned");
    }
    if (md.data_bytes != G::kDataBytes) {
        fail("data_bytes=" + std::to_string(md.data_bytes) + " expected " +
             std::to_string(G::kDataBytes));
    }
    if (md.data_start + md.data_bytes != md.file_bytes) {
        fail("data_start + data_bytes != file_bytes");
    }
    if (md.num_tensors != G::kNumTensors) {
        fail("num_tensors=" + std::to_string(md.num_tensors) + " expected " +
             std::to_string(G::kNumTensors));
    }
    if (md.text_layers != G::kTextLayers) {
        fail("text_layers=" + std::to_string(md.text_layers) + " expected " +
             std::to_string(G::kTextLayers));
    }
    if (md.vision_layers != G::kVisionLayers) {
        fail("vision_layers=" + std::to_string(md.vision_layers) + " expected " +
             std::to_string(G::kVisionLayers));
    }
    if (md.has_audio_tensor) {
        fail("audio tower tensors present (expected audio_tower_stripped)");
    }
    auto meta_is = [&md, &fail](const char* key, const char* want) {
        const auto it = md.meta.find(key);
        if (it == md.meta.end() || it->second != want) {
            fail(std::string("metadata ") + key + " expected '" + want + "'");
        }
    };
    meta_is("format", "pt");
    meta_is("quantization", "WHT128-HLUT4+HLUT6+Q8_L1_SRAM");
    meta_is("base_model", "google/embeddinggemma-biomed");
    meta_is("audio_tower_stripped", "true");
    meta_is("fp16_activations_banned", "true");
    meta_is("trained_mrl_shells", "768,512,256");
    meta_is("dma_alignment_bytes", "8192");
    meta_is("license", "health-ai-developer-foundations");

    if (md.n_f32 != G::kF32Tensors) fail("F32 tensor count mismatch");
    if (md.n_bf16 != G::kBf16Tensors) fail("BF16 tensor count mismatch");
    if (md.n_i8 != G::kI8Tensors) fail("I8 tensor count mismatch");
    if (md.n_u8 != G::kU8Tensors) fail("U8 tensor count mismatch");
    if (md.n_q8 != G::kQ8Tensors) fail("wht128_q8 tensor count mismatch");
    if (md.n_hlut4 != G::kHlut4Tensors) fail("wht128_hlut4 tensor count mismatch");
    if (md.n_hlut6 != G::kHlut6Tensors) fail("wht128_hlut6 tensor count mismatch");
    if (md.n_codebooks != G::kCodebookTensors) fail("wht128_hlut4_codebook tensor count mismatch");

    if (md.q8_payload != G::kTextQ8PayloadBytes) fail("q8 payload byte sum mismatch");
    if (md.q8_scales != G::kTextQ8ScalesBytes) fail("q8 scales byte sum mismatch");
    if (md.hlut6_payload != G::kTextHlut6PayloadBytes) fail("hlut6 payload byte sum mismatch");
    if (md.hlut6_scales != G::kTextHlut6ScalesBytes) fail("hlut6 scales byte sum mismatch");
    if (md.hlut4_payload != G::kVisionHlut4PayloadBytes) fail("hlut4 payload byte sum mismatch");
    if (md.hlut4_scales != G::kVisionHlut4ScalesBytes) fail("hlut4 scales byte sum mismatch");
    if (md.hlut4_codebook != G::kVisionHlut4CodebookBytes) fail("hlut4 codebook byte sum mismatch");

    const uint64_t text_quant = md.q8_payload + md.q8_scales + md.hlut6_payload + md.hlut6_scales;
    const uint64_t vision_quant = md.hlut4_payload + md.hlut4_scales + md.hlut4_codebook;
    if (text_quant != G::kTextQuantPayloadAuxBytes) fail("text quantized payload+aux byte sum mismatch");
    if (vision_quant != G::kPackedVisionBytes) fail("vision packed byte sum mismatch");
    if (text_quant + G::kTextPackedOverheadBytes != G::kPackedTextBytes) {
        fail("text packed graph accounting mismatch");
    }
    if (G::kPackedTextBytes + G::kPackedVisionBytes != G::kPackedTotalBytes) {
        fail("text + vision packed graph total mismatch");
    }

    for (const auto& t : md.tensors) {
        if (t.begin > t.end) {
            fail("tensor with begin > end: " + t.name);
            break;
        }
        if (t.end > md.data_bytes) {
            fail("tensor data_offsets exceed data region: " + t.name);
            break;
        }
        if ((t.begin % G::kTensorStartAlignBytes) != 0u) {
            fail("tensor start not 64-byte aligned: " + t.name);
            break;
        }
    }
    return r;
}

bool advise_dontneed(const std::string& path, uint64_t offset, uint64_t bytes) {
#if defined(POSIX_FADV_DONTNEED)
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    const int rc = ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes),
                                   POSIX_FADV_DONTNEED);
    ::close(fd);
    return rc == 0;
#else
    (void)path;
    (void)offset;
    (void)bytes;
    return false;
#endif
}

std::vector<uint8_t> read_file_range(const std::string& path, uint64_t offset, uint64_t bytes,
                                     bool drop_cache) {
    std::vector<uint8_t> out;
    if (bytes == 0u) return out;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open for range read: " + path + ": " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("fstat failed for range read: " + err);
    }
    if (offset > static_cast<uint64_t>(st.st_size) ||
        bytes > static_cast<uint64_t>(st.st_size) - offset) {
        ::close(fd);
        throw std::runtime_error("range read exceeds file size: " + path);
    }
    out.resize(static_cast<size_t>(bytes));
    try {
        pread_exact(fd, out.data(), static_cast<size_t>(bytes), static_cast<off_t>(offset),
                    "range read");
    } catch (...) {
        ::close(fd);
        throw;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (drop_cache) {
        (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes),
                              POSIX_FADV_DONTNEED);
    }
#else
    (void)drop_cache;
#endif
    ::close(fd);
    return out;
}

StreamStats stream_file_chunks(const std::string& path, uint64_t offset, uint64_t bytes,
                               uint64_t chunk_bytes,
                               const std::function<bool(const uint8_t*, size_t, uint64_t)>& sink,
                               bool drop_cache) {
    if (chunk_bytes == 0u) throw std::runtime_error("chunk_bytes must be non-zero");
    StreamStats stats;
    if (bytes == 0u) return stats;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open for streaming: " + path + ": " + std::strerror(errno));
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        const std::string err = std::strerror(errno);
        ::close(fd);
        throw std::runtime_error("fstat failed for streaming: " + err);
    }
    if (offset > static_cast<uint64_t>(st.st_size) ||
        bytes > static_cast<uint64_t>(st.st_size) - offset) {
        ::close(fd);
        throw std::runtime_error("stream range exceeds file size: " + path);
    }
    std::vector<uint8_t> buf(static_cast<size_t>(chunk_bytes));
    uint64_t done = 0;
    try {
        while (done < bytes) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, bytes - done));
            const uint64_t abs = offset + done;
            pread_exact(fd, buf.data(), take, static_cast<off_t>(abs), "stream chunk");
            stats.bytes += take;
            stats.chunks += 1u;
            const bool keep_going = sink(buf.data(), take, abs);
#if defined(POSIX_FADV_DONTNEED)
            if (drop_cache) {
                (void)::posix_fadvise(fd, static_cast<off_t>(abs), static_cast<off_t>(take),
                                      POSIX_FADV_DONTNEED);
                stats.fadvise_calls += 1u;
            }
#else
            (void)drop_cache;
#endif
            done += take;
            if (!keep_going) break;
        }
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    return stats;
}

// ---------------------------------------------------------------------------
// SpotWatchdog
// ---------------------------------------------------------------------------
SpotWatchdog::SpotWatchdog(uint64_t timeout_seconds) : timeout_seconds_(timeout_seconds) {}

SpotWatchdog::~SpotWatchdog() { disarm(); }

void SpotWatchdog::arm() {
    std::lock_guard<std::mutex> lk(mu_);
    if (armed_) return;
    disarm_ = false;
    expired_ = false;
    deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds_);
    armed_ = true;
    if (thread_.joinable()) thread_.join();
    thread_ = std::thread(&SpotWatchdog::run, this);
}

void SpotWatchdog::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        if (disarm_) return;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline_) break;
        cv_.wait_until(lk, deadline_, [this] { return disarm_; });
    }
    if (disarm_) return;
    expired_ = true;
    lk.unlock();
    // Graceful teardown only: the daemon's SIGTERM handler stops accept(), drains for 15 s, and
    // exits. SIGKILL is never used.
    ::raise(SIGTERM);
}

void SpotWatchdog::disarm() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        disarm_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) {
        if (thread_.get_id() != std::this_thread::get_id()) {
            thread_.join();
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    armed_ = false;
}

bool SpotWatchdog::armed() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return armed_;
}

bool SpotWatchdog::expired() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return expired_;
}

uint64_t SpotWatchdog::remaining_seconds() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!armed_ || expired_) return 0u;
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline_) return 0u;
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(deadline_ - now).count());
}

// ---------------------------------------------------------------------------
// Memory accounting
// ---------------------------------------------------------------------------
uint64_t host_total_memory_bytes() noexcept {
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_size <= 0) return 0u;
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
}

uint64_t host_available_memory_bytes() noexcept {
    const long pages = ::sysconf(_SC_AVPHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page_size <= 0) return 0u;
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
}

MemoryAccounting compute_memory_accounting() {
    MemoryAccounting a;
    a.device_resident_bytes = a.packed_graph_bytes + a.staging_chunk_bytes + a.activation_budget_bytes;
    a.uma_resident_bytes = a.device_resident_bytes + a.checkpoint_bytes;
    a.rtx_pro_6000_fits = a.device_resident_bytes <= a.rtx_pro_6000_vram_bytes;
    a.rtx_pro_6000_headroom_bytes =
        a.rtx_pro_6000_fits ? (a.rtx_pro_6000_vram_bytes - a.device_resident_bytes) : 0u;
    a.dgx_spark_gb10_fits = a.uma_resident_bytes <= a.dgx_spark_gb10_uma_bytes;
    a.dgx_spark_gb10_headroom_bytes =
        a.dgx_spark_gb10_fits ? (a.dgx_spark_gb10_uma_bytes - a.uma_resident_bytes) : 0u;
    a.host_total_bytes = host_total_memory_bytes();
    a.host_available_bytes = host_available_memory_bytes();
    return a;
}

std::string memory_accounting_json(const MemoryAccounting& a) {
    std::ostringstream oss;
    oss << "{\"checkpoint_bytes\":" << a.checkpoint_bytes
        << ",\"packed_graph_bytes\":" << a.packed_graph_bytes
        << ",\"staging_chunk_bytes\":" << a.staging_chunk_bytes
        << ",\"activation_budget_bytes\":" << a.activation_budget_bytes
        << ",\"device_resident_bytes\":" << a.device_resident_bytes
        << ",\"uma_resident_bytes\":" << a.uma_resident_bytes
        << ",\"rtx_pro_6000_vram_bytes\":" << a.rtx_pro_6000_vram_bytes
        << ",\"rtx_pro_6000_headroom_bytes\":" << a.rtx_pro_6000_headroom_bytes
        << ",\"rtx_pro_6000_fits\":" << (a.rtx_pro_6000_fits ? "true" : "false")
        << ",\"dgx_spark_gb10_uma_bytes\":" << a.dgx_spark_gb10_uma_bytes
        << ",\"dgx_spark_gb10_headroom_bytes\":" << a.dgx_spark_gb10_headroom_bytes
        << ",\"dgx_spark_gb10_fits\":" << (a.dgx_spark_gb10_fits ? "true" : "false")
        << ",\"host_total_bytes\":" << a.host_total_bytes
        << ",\"host_available_bytes\":" << a.host_available_bytes << "}";
    return oss.str();
}

} // namespace eg
