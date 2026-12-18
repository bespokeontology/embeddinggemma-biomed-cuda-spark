// SPDX-License-Identifier: Apache-2.0
// Host-callable CUDA backend interface for the Track 3 embedding frontend.
// The host build links the stub implementation (cuda/eg_wht128_kernels_stub.cpp), which reports
// available() == false and refuses load()/encode() so no fake silicon is ever served.
#pragma once

#include "eg_image.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace eg {

struct EmbeddingOutput {
    std::vector<float> emb768; // L2-normalized 768d
    std::vector<float> emb512; // sliced + L2 re-normalized 512d
    std::vector<float> emb256; // sliced + L2 re-normalized 256d
    int seq_len = 0;
    int vision_soft_tokens = 0;
    int nan_inf_count = 0;
};

// Thrown by the CUDA build when a request reaches a forward path that is not implemented in this
// kernel-substrate release. The frontend maps it to a structured HTTP 501 response.
class BackendNotImplemented : public std::runtime_error {
public:
    explicit BackendNotImplemented(const std::string& what) : std::runtime_error(what) {}
};

class CudaBackend {
public:
    virtual ~CudaBackend() = default;

    // True only for a real CUDA build that has successfully loaded the checkpoint.
    virtual bool available() const noexcept = 0;
    virtual const char* backend_name() const noexcept = 0;

    // Verify the checkpoint geometry, initialize the CUDA device, and run the in-register WHT128
    // device self-test. Throws std::runtime_error on any failure.
    virtual void load(int device_id, const std::string& weight_root,
                      const std::string& safetensors_path) = 0;

    virtual EmbeddingOutput encode_text(const std::string& text, int max_seq_len) = 0;
    virtual EmbeddingOutput encode_multimodal(const std::string& text,
                                              const std::vector<PreparedVisionInput>& images,
                                              int max_seq_len) = 0;

    // One-line device summary for /healthz (no secrets, no host paths).
    virtual std::string device_summary() const = 0;
};

// Defined in cuda/eg_cuda_backend.cu (CUDA build) or cuda/eg_wht128_kernels_stub.cpp (host build).
std::unique_ptr<CudaBackend> make_cuda_backend();

} // namespace eg
