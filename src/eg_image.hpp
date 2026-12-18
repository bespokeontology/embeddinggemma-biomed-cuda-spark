// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 PNG/PPM Decoder + Aspect-Ratio-Preserving Bicubic Resizer for Gemma4V Vision Encoder
#pragma once

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace eg {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb; // H * W * 3 (RGB8)
};

namespace img_detail {

inline uint32_t read_be32(const uint8_t* p) noexcept {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline uint8_t paeth(int a, int b, int c) noexcept {
    int p = a + b - c;
    int pa = std::abs(p - a);
    int pb = std::abs(p - b);
    int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

inline RgbImage decode_png_bytes(const std::vector<uint8_t>& data) {
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (data.size() < 33 || std::memcmp(data.data(), sig, 8) != 0) {
        throw std::runtime_error("Invalid PNG signature");
    }
    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0, interlace = 0;
    std::vector<uint8_t> plte;
    std::vector<uint8_t> idat;

    size_t pos = 8;
    while (pos + 12 <= data.size()) {
        uint32_t len = read_be32(data.data() + pos);
        const char* type = reinterpret_cast<const char*>(data.data() + pos + 4);
        pos += 8;
        if (pos + len + 4 > data.size()) break;
        const uint8_t* chunk = data.data() + pos;
        if (std::memcmp(type, "IHDR", 4) == 0 && len >= 13) {
            w = read_be32(chunk);
            h = read_be32(chunk + 4);
            bit_depth = chunk[8];
            color_type = chunk[9];
            interlace = chunk[12];
        } else if (std::memcmp(type, "PLTE", 4) == 0) {
            plte.assign(chunk, chunk + len);
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), chunk, chunk + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += len + 4;
    }
    if (w == 0 || h == 0 || interlace != 0) {
        throw std::runtime_error("Unsupported PNG dimensions or interlacing");
    }
    if (bit_depth != 8 && bit_depth != 16) {
        throw std::runtime_error("Unsupported PNG bit depth: " + std::to_string(bit_depth));
    }
    int channels = 0;
    switch (color_type) {
        case 0: channels = 1; break; // Gray
        case 2: channels = 3; break; // RGB
        case 3: channels = 1; break; // Indexed
        case 4: channels = 2; break; // Gray+Alpha
        case 6: channels = 4; break; // RGBA
        default: throw std::runtime_error("Unsupported PNG color type");
    }
    const int bpp = channels * (bit_depth / 8);
    const size_t stride = size_t(w) * size_t(bpp);
    const size_t raw_size = size_t(h) * (stride + 1);
    std::vector<uint8_t> raw(raw_size);

    z_stream zs{};
    if (inflateInit(&zs) != Z_OK) throw std::runtime_error("zlib inflateInit failed");
    zs.next_in = idat.data();
    zs.avail_in = static_cast<uInt>(idat.size());
    zs.next_out = raw.data();
    zs.avail_out = static_cast<uInt>(raw.size());
    int zret = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (zret != Z_STREAM_END && zret != Z_OK) {
        throw std::runtime_error("PNG zlib inflate failed");
    }

    std::vector<uint8_t> recon(size_t(h) * stride);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t filter = raw[size_t(y) * (stride + 1)];
        const uint8_t* src = raw.data() + size_t(y) * (stride + 1) + 1;
        uint8_t* dst = recon.data() + size_t(y) * stride;
        const uint8_t* prev = (y > 0) ? (recon.data() + size_t(y - 1) * stride) : nullptr;
        for (size_t x = 0; x < stride; ++x) {
            const uint8_t a = (x >= size_t(bpp)) ? dst[x - size_t(bpp)] : 0;
            const uint8_t b = prev ? prev[x] : 0;
            const uint8_t c = (prev && x >= size_t(bpp)) ? prev[x - size_t(bpp)] : 0;
            uint8_t v = src[x];
            switch (filter) {
                case 0: break;
                case 1: v = static_cast<uint8_t>(v + a); break;
                case 2: v = static_cast<uint8_t>(v + b); break;
                case 3: v = static_cast<uint8_t>(v + ((int(a) + int(b)) >> 1)); break;
                case 4: v = static_cast<uint8_t>(v + paeth(a, b, c)); break;
                default: throw std::runtime_error("Unknown PNG filter");
            }
            dst[x] = v;
        }
    }

    RgbImage out;
    out.width = static_cast<int>(w);
    out.height = static_cast<int>(h);
    out.rgb.resize(size_t(w) * size_t(h) * 3u);
    const int step = bit_depth / 8;
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* row = recon.data() + size_t(y) * stride;
        uint8_t* dst = out.rgb.data() + size_t(y) * size_t(w) * 3u;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* px = row + size_t(x) * size_t(bpp);
            if (color_type == 2) {
                dst[3 * x + 0] = px[0];
                dst[3 * x + 1] = px[step];
                dst[3 * x + 2] = px[2 * step];
            } else if (color_type == 6) {
                // Composite RGBA onto white background (matching standard document/lab screenshot rendering)
                const float alpha = float(px[3 * step]) / 255.0f;
                for (int c = 0; c < 3; ++c) {
                    float fg = float(px[c * step]);
                    float bg = 255.0f;
                    dst[3 * x + c] = static_cast<uint8_t>(std::clamp(std::lround(fg * alpha + bg * (1.0f - alpha)), 0L, 255L));
                }
            } else if (color_type == 0 || color_type == 4) {
                uint8_t g = px[0];
                dst[3 * x + 0] = g; dst[3 * x + 1] = g; dst[3 * x + 2] = g;
            } else if (color_type == 3) {
                size_t idx = size_t(px[0]) * 3u;
                if (idx + 2 < plte.size()) {
                    dst[3 * x + 0] = plte[idx];
                    dst[3 * x + 1] = plte[idx + 1];
                    dst[3 * x + 2] = plte[idx + 2];
                }
            }
        }
    }
    return out;
}

inline RgbImage decode_ppm_bytes(const std::vector<uint8_t>& data) {
    size_t i = 0;
    auto skip_ws = [&]() {
        while (i < data.size()) {
            if (data[i] == '#') { while (i < data.size() && data[i] != '\n') ++i; }
            else if (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n') ++i;
            else break;
        }
    };
    auto next_tok = [&]() {
        skip_ws();
        std::string t;
        while (i < data.size() && data[i] > ' ' && data[i] != '#') t.push_back(static_cast<char>(data[i++]));
        return t;
    };
    std::string magic = next_tok();
    if (magic != "P6") throw std::runtime_error("Unsupported PPM magic");
    int w = std::stoi(next_tok());
    int h = std::stoi(next_tok());
    int maxv = std::stoi(next_tok());
    if (maxv != 255 || w <= 0 || h <= 0) throw std::runtime_error("Invalid PPM header");
    if (i < data.size()) ++i; // single whitespace byte
    const size_t need = size_t(w) * size_t(h) * 3u;
    if (i + need > data.size()) throw std::runtime_error("Truncated PPM body");
    RgbImage out;
    out.width = w;
    out.height = h;
    out.rgb.assign(data.begin() + static_cast<ptrdiff_t>(i), data.begin() + static_cast<ptrdiff_t>(i + need));
    return out;
}

inline float cubic_weight(float x) noexcept {
    x = std::fabs(x);
    constexpr float a = -0.5f;
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

} // namespace img_detail

inline RgbImage load_image_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open image file: " + path);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() >= 8 && bytes[0] == 137 && bytes[1] == 80 && bytes[2] == 78 && bytes[3] == 71) {
        return img_detail::decode_png_bytes(bytes);
    }
    if (bytes.size() >= 2 && bytes[0] == 'P' && bytes[1] == '6') {
        return img_detail::decode_ppm_bytes(bytes);
    }
    throw std::runtime_error("Unsupported image format (expected PNG or P6 PPM): " + path);
}

struct PreparedVisionInput {
    int width = 0;        // resized W (multiple of 48)
    int height = 0;       // resized H (multiple of 48)
    int patches_x = 0;    // W / 16
    int patches_y = 0;    // H / 16
    int soft_tokens = 0;  // (patches_x / 3) * (patches_y / 3)
    // Planar CHW float32 in [-1.0, 1.0]: [3, height, width]
    std::vector<float> chw_norm;
};

// Exact aspect-ratio-preserving bicubic resize for Gemma4V (patch=16, merge=3 -> grid unit 48).
inline PreparedVisionInput prepare_gemma4v_image(const RgbImage& img,
                                                 int max_soft_tokens = 280,
                                                 int patch_size = 16,
                                                 int merge_size = 3) {
    max_soft_tokens = std::clamp(max_soft_tokens, 70, 1120);
    const int unit = patch_size * merge_size; // 48
    const double aspect = double(img.width) / double(std::max(1, img.height));

    // Find grid (gx, gy) of soft tokens preserving aspect ratio with gx * gy <= max_soft_tokens.
    int best_gx = 1, best_gy = 1;
    double best_score = -1e18;
    const int max_side = max_soft_tokens;
    for (int gy = 1; gy <= max_side; ++gy) {
        int gx_max = max_soft_tokens / gy;
        if (gx_max < 1) break;
        int gx_ideal = std::clamp(static_cast<int>(std::llround(double(gy) * aspect)), 1, gx_max);
        for (int gx = std::max(1, gx_ideal - 1); gx <= std::min(gx_max, gx_ideal + 1); ++gx) {
            const int toks = gx * gy;
            const double ratio_err = std::fabs(std::log((double(gx) / double(gy)) / aspect));
            // Strongly prefer matching aspect ratio while maximizing token utilization up to budget.
            const double score = double(toks) / double(max_soft_tokens) - 2.5 * ratio_err;
            if (score > best_score) {
                best_score = score;
                best_gx = gx;
                best_gy = gy;
            }
        }
    }

    PreparedVisionInput out;
    out.width = best_gx * unit;
    out.height = best_gy * unit;
    out.patches_x = out.width / patch_size;
    out.patches_y = out.height / patch_size;
    out.soft_tokens = best_gx * best_gy;
    out.chw_norm.resize(3u * size_t(out.height) * size_t(out.width));

    const float scale_x = float(img.width) / float(out.width);
    const float scale_y = float(img.height) / float(out.height);
    const size_t plane = size_t(out.height) * size_t(out.width);

    for (int y = 0; y < out.height; ++y) {
        const float sy = (float(y) + 0.5f) * scale_y - 0.5f;
        const int iy0 = static_cast<int>(std::floor(sy));
        float wy[4];
        int yidx[4];
        float wy_sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            int yy = std::clamp(iy0 + k - 1, 0, img.height - 1);
            yidx[k] = yy;
            wy[k] = img_detail::cubic_weight(sy - float(iy0 + k - 1));
            wy_sum += wy[k];
        }
        for (int k = 0; k < 4; ++k) wy[k] /= wy_sum;

        for (int x = 0; x < out.width; ++x) {
            const float sx = (float(x) + 0.5f) * scale_x - 0.5f;
            const int ix0 = static_cast<int>(std::floor(sx));
            float wx[4];
            int xidx[4];
            float wx_sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                int xx = std::clamp(ix0 + k - 1, 0, img.width - 1);
                xidx[k] = xx;
                wx[k] = img_detail::cubic_weight(sx - float(ix0 + k - 1));
                wx_sum += wx[k];
            }
            for (int k = 0; k < 4; ++k) wx[k] /= wx_sum;

            float acc[3] = {0.0f, 0.0f, 0.0f};
            for (int ky = 0; ky < 4; ++ky) {
                const uint8_t* row = img.rgb.data() + size_t(yidx[ky]) * size_t(img.width) * 3u;
                for (int kx = 0; kx < 4; ++kx) {
                    const float w = wy[ky] * wx[kx];
                    const uint8_t* px = row + size_t(xidx[kx]) * 3u;
                    acc[0] += w * float(px[0]);
                    acc[1] += w * float(px[1]);
                    acc[2] += w * float(px[2]);
                }
            }
            const size_t pix = size_t(y) * size_t(out.width) + size_t(x);
            for (int c = 0; c < 3; ++c) {
                const float v01 = std::clamp(acc[c] / 255.0f, 0.0f, 1.0f);
                // Exact Gemma4V normalization: 2 * (pixel/255) - 1 in [-1, 1]
                out.chw_norm[size_t(c) * plane + pix] = 2.0f * v01 - 1.0f;
            }
        }
    }
    return out;
}

} // namespace eg
