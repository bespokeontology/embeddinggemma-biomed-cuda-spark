// SPDX-License-Identifier: Apache-2.0
// Host-build fallback for the CUDA kernel launch interface and the CUDA backend factory.
// Compiled with g++ when nvcc is not available (EG_ENABLE_CUDA=0). Every kernel launch and every
// backend entry point refuses to run: there is no CPU fallback and no fake silicon.
#include "eg_wht128_kernels.cuh"
#include "eg_cuda_backend.hpp"

#include <memory>
#include <stdexcept>
#include <string>

namespace eg {
namespace {

[[noreturn]] void refuse_kernel(const char* name) {
    throw std::runtime_error(std::string("CUDA kernel '") + name +
                             "' is unavailable in the host build (EG_ENABLE_CUDA=0)");
}

class HostStubBackend final : public CudaBackend {
public:
    bool available() const noexcept override { return false; }

    const char* backend_name() const noexcept override { return "host-stub-no-cuda-backend"; }

    void load(int device_id, const std::string& weight_root,
              const std::string& safetensors_path) override {
        (void)device_id;
        (void)weight_root;
        (void)safetensors_path;
        throw std::runtime_error(
            "host_build_has_no_cuda_backend: rebuild with nvcc for -arch=sm_120 (RTX PRO 6000) "
            "or -arch=sm_121a (DGX Spark GB10); CPU neural fallback is banned");
    }

    EmbeddingOutput encode_text(const std::string& text, int max_seq_len) override {
        (void)text;
        (void)max_seq_len;
        throw BackendNotImplemented("host_build_has_no_cuda_backend");
    }

    EmbeddingOutput encode_multimodal(const std::string& text,
                                      const std::vector<PreparedVisionInput>& images,
                                      int max_seq_len) override {
        (void)text;
        (void)images;
        (void)max_seq_len;
        throw BackendNotImplemented("host_build_has_no_cuda_backend");
    }

    std::string device_summary() const override {
        return "host-stub (EG_ENABLE_CUDA=0; no accelerator, no CPU fallback)";
    }
};

} // namespace

void launch_wht128_bf16(const uint16_t* d_in_bf16, uint16_t* d_out_bf16,
                        const uint64_t* d_signs_2u64_or_null, int M, int K, EgCudaStream stream) {
    (void)d_in_bf16;
    (void)d_out_bf16;
    (void)d_signs_2u64_or_null;
    (void)M;
    (void)K;
    (void)stream;
    refuse_kernel("launch_wht128_bf16");
}

void launch_hlut4_dequant_bf16(const Hlut4TensorView& w, const uint64_t* d_signs_2u64,
                               uint16_t* d_out_bf16, EgCudaStream stream) {
    (void)w;
    (void)d_signs_2u64;
    (void)d_out_bf16;
    (void)stream;
    refuse_kernel("launch_hlut4_dequant_bf16");
}

void launch_hlut4_gemv_bf16(const uint16_t* d_x_bf16, const Hlut4TensorView& w, float* d_y_f32,
                            int M, EgCudaStream stream) {
    (void)d_x_bf16;
    (void)w;
    (void)d_y_f32;
    (void)M;
    (void)stream;
    refuse_kernel("launch_hlut4_gemv_bf16");
}

std::unique_ptr<CudaBackend> make_cuda_backend() {
    return std::make_unique<HostStubBackend>();
}

} // namespace eg
