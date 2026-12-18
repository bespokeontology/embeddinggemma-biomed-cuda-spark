// SPDX-License-Identifier: Apache-2.0
// CUDA build backend for the Track 3 frontend.
//
// What this backend does in this release:
//   1. verifies the live device is Blackwell sm_120 (RTX PRO 6000) or sm_121a (DGX Spark GB10)
//   2. parses and verifies the exact 550,965,824 B safetensors geometry
//   3. runs an on-device self-test of the in-register WHT128 kernel and the HLUT4 GEMV kernel
//      against host FP32 references
//   4. streams a real tensor through the POSIX_FADV_DONTNEED UMA path and checks 8,192 B alignment
//
// What this backend does NOT do in this release:
//   The full 24-layer text + 16-layer vision transformer forward pass (tokenizer, attention, RoPE,
//   PLE, GeGLU, MRL pooling) is not implemented in this kernel-substrate Track 3 release. Requests
//   that reach encode_text()/encode_multimodal() throw BackendNotImplemented and the frontend
//   returns a structured HTTP 501. No fake output is ever produced.
#include "eg_cuda_backend.hpp"
#include "eg_cuda_runtime.cuh"
#include "eg_hlut4.hpp"
#include "eg_spark_runtime.hpp"
#include "eg_wht128_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace eg {
namespace {

inline uint16_t h_f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float h_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename T>
void upload_vector(EgAlignedDeviceBuffer& buf, const std::vector<T>& v) {
    buf.allocate(static_cast<uint64_t>(v.size()) * sizeof(T), 256u);
    EG_CUDA_CHECK(cudaMemcpy(buf.get(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}

// Deterministic test input in [-1, 1].
std::vector<float> deterministic_vector(size_t n, uint64_t seed) {
    std::vector<float> v(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint64_t r = s * 0x2545F4914F6CDD1DULL;
        v[i] = (static_cast<float>((r >> 40) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
    }
    return v;
}

class CudaBlackwellBackend final : public CudaBackend {
public:
    bool available() const noexcept override { return loaded_; }
    const char* backend_name() const noexcept override { return "cuda-blackwell-wht128"; }

    void load(int device_id, const std::string& weight_root,
              const std::string& safetensors_path) override {
        loaded_ = false;
        EG_CUDA_CHECK(cudaSetDevice(device_id));
        info_ = eg_query_device(device_id);
        if (!info_.supported) {
            throw std::runtime_error("unsupported GPU compute capability " +
                                     std::to_string(info_.sm_major) + "." +
                                     std::to_string(info_.sm_minor) +
                                     " (expected sm_120 RTX PRO 6000 or sm_121a DGX Spark GB10)");
        }
        std::string path = safetensors_path;
        if (path.empty()) {
            path = weight_root + "/embeddinggemma-biomed-wht128-hlut4-q8.safetensors";
        }
        md_ = parse_safetensors_metadata(path);
        const CheckResult geo = verify_checkpoint_geometry(md_);
        if (!geo.ok) {
            throw std::runtime_error("checkpoint geometry verification failed: " + geo.error);
        }

        run_wht128_kernel_self_test();
        run_hlut4_gemv_kernel_self_test();
        run_uma_stream_self_test();

        loaded_ = true;
    }

    EmbeddingOutput encode_text(const std::string& text, int max_seq_len) override {
        (void)text;
        (void)max_seq_len;
        if (!loaded_) throw std::runtime_error("cuda_backend_not_loaded");
        throw BackendNotImplemented(
            "cuda_forward_not_implemented_track3_kernel_substrate: WHT128/HLUT4 kernels and "
            "loader are built, but the 24L text + 16L vision forward pass is not part of this "
            "release");
    }

    EmbeddingOutput encode_multimodal(const std::string& text,
                                      const std::vector<PreparedVisionInput>& images,
                                      int max_seq_len) override {
        (void)text;
        (void)images;
        (void)max_seq_len;
        if (!loaded_) throw std::runtime_error("cuda_backend_not_loaded");
        throw BackendNotImplemented(
            "cuda_forward_not_implemented_track3_kernel_substrate: vision forward pass is not "
            "part of this release");
    }

    std::string device_summary() const override {
        if (!loaded_) return std::string("cuda-unloaded|") + info_.arch_label;
        return std::string("name=") + info_.name + "|arch=" + info_.arch_label +
               "|total_bytes=" + std::to_string(info_.total_bytes) +
               "|free_bytes=" + std::to_string(info_.free_bytes) +
               "|uma=" + (info_.unified_memory ? "true" : "false") +
               "|wht128_selftest=pass|hlut4_gemv_selftest=pass|uma_stream_chunks=" +
               std::to_string(streamer_.chunks()) +
               "|forward=not_implemented";
    }

private:
    void run_wht128_kernel_self_test() {
        constexpr int kK = 128;
        const std::vector<float> h_in = deterministic_vector(kK, 0x1234ULL);
        std::vector<float> h_ref = h_in;
        wht128_signed_inplace(h_ref.data(), 0);

        std::vector<uint16_t> h_in_bf16(kK);
        for (int i = 0; i < kK; ++i) h_in_bf16[static_cast<size_t>(i)] = h_f32_to_bf16(h_in[static_cast<size_t>(i)]);
        const std::vector<uint64_t> signs = {eg_wht_sign_word(0, 0), eg_wht_sign_word(0, 1)};

        EgAlignedDeviceBuffer d_in, d_out, d_signs;
        upload_vector(d_in, h_in_bf16);
        d_out.allocate(static_cast<uint64_t>(kK) * sizeof(uint16_t), 256u);
        upload_vector(d_signs, signs);

        launch_wht128_bf16(static_cast<const uint16_t*>(d_in.get()),
                           static_cast<uint16_t*>(d_out.get()),
                           static_cast<const uint64_t*>(d_signs.get()), 1, kK, nullptr);
        EG_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_out_bf16(kK);
        EG_CUDA_CHECK(cudaMemcpy(h_out_bf16.data(), d_out.get(), h_out_bf16.size() * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (int i = 0; i < kK; ++i) {
            const float got = h_bf16_to_f32(h_out_bf16[static_cast<size_t>(i)]);
            max_err = std::max(max_err, std::fabs(got - h_ref[static_cast<size_t>(i)]));
            max_ref = std::max(max_ref, std::fabs(h_ref[static_cast<size_t>(i)]));
        }
        if (max_err > 0.02f * std::max(1.0f, max_ref)) {
            throw std::runtime_error("WHT128 device self-test failed: max_abs_err=" +
                                     std::to_string(max_err));
        }
    }

    void run_hlut4_gemv_kernel_self_test() {
        constexpr int kRows = 2;
        constexpr int kCols = 128;
        const std::vector<float> W = deterministic_vector(static_cast<size_t>(kRows * kCols), 0x5678ULL);
        const Hlut4Matrix qm = quantize_wht128_hlut4(W.data(), kRows, kCols);

        const std::vector<float> x = deterministic_vector(kCols, 0x9ABCULL);
        std::vector<uint16_t> x_bf16(kCols);
        for (int i = 0; i < kCols; ++i) x_bf16[static_cast<size_t>(i)] = h_f32_to_bf16(x[static_cast<size_t>(i)]);

        std::vector<uint16_t> scales_bf16(qm.scales.size());
        for (size_t i = 0; i < qm.scales.size(); ++i) {
            scales_bf16[i] = h_f32_to_bf16(qm.scales[i]);
        }
        const std::vector<float> codebook(qm.codebook.begin(), qm.codebook.end());

        EgAlignedDeviceBuffer d_x, d_packed, d_scales, d_codebook, d_y;
        upload_vector(d_x, x_bf16);
        upload_vector(d_packed, qm.nibbles);
        upload_vector(d_scales, scales_bf16);
        upload_vector(d_codebook, codebook);
        d_y.allocate(static_cast<uint64_t>(kRows) * sizeof(float), 256u);

        Hlut4TensorView view;
        view.packed = static_cast<const uint8_t*>(d_packed.get());
        view.scales_bf16 = static_cast<const uint16_t*>(d_scales.get());
        view.codebook_f32 = static_cast<const float*>(d_codebook.get());
        view.rows = kRows;
        view.cols = kCols;
        launch_hlut4_gemv_bf16(static_cast<const uint16_t*>(d_x.get()), view,
                               static_cast<float*>(d_y.get()), 1, nullptr);
        EG_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_y(kRows);
        EG_CUDA_CHECK(cudaMemcpy(h_y.data(), d_y.get(), h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Host FP32 reference in the rotated domain: sum_j x[j] * (codebook[nib] * scale).
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (int r = 0; r < kRows; ++r) {
            float acc = 0.0f;
            for (int g = 0; g < kCols / 32; ++g) {
                const float sc = h_bf16_to_f32(scales_bf16[static_cast<size_t>(r * (kCols / 32) + g)]);
                for (int j = 0; j < 32; ++j) {
                    const int col = g * 32 + j;
                    const uint8_t byte = qm.nibbles[static_cast<size_t>(r * (kCols / 2) + col / 2)];
                    const uint32_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0Fu);
                    acc += x[static_cast<size_t>(col)] * (qm.codebook[nib] * sc);
                }
            }
            max_err = std::max(max_err, std::fabs(h_y[static_cast<size_t>(r)] - acc));
            max_ref = std::max(max_ref, std::fabs(acc));
        }
        if (max_err > 0.02f * std::max(1.0f, max_ref)) {
            throw std::runtime_error("HLUT4 GEMV device self-test failed: max_abs_err=" +
                                     std::to_string(max_err));
        }
    }

    void run_uma_stream_self_test() {
        const SafetensorsTensor* probe = nullptr;
        for (const auto& t : md_.tensors) {
            if (t.name == "blk.0.attn_q_norm.weight") {
                probe = &t;
                break;
            }
        }
        if (probe == nullptr) {
            throw std::runtime_error("UMA stream self-test: probe tensor not found");
        }
        std::unique_ptr<EgAlignedDeviceBuffer> buf =
            eg_load_safetensors_tensor(md_, *probe, streamer_, nullptr);
        if (!buf->valid() || (reinterpret_cast<uintptr_t>(buf->get()) % GeometryExpectation::kDmaAlignmentBytes) != 0u) {
            throw std::runtime_error("UMA stream self-test: 8192-byte device alignment failed");
        }
    }

    bool loaded_ = false;
    EgDeviceInfo info_;
    SafetensorsMetadata md_;
    UmaStreamer streamer_;
};

} // namespace

std::unique_ptr<CudaBackend> make_cuda_backend() {
    return std::make_unique<CudaBlackwellBackend>();
}

} // namespace eg
