// SPDX-License-Identifier: Apache-2.0
// CUDA runtime helpers for the Track 3 Blackwell / DGX Spark engine:
//   - error checking (eg_cuda_check / EG_CUDA_CHECK)
//   - device capability query (sm_120 RTX PRO 6000, sm_121a DGX Spark GB10)
//   - 8,192-byte DMA-aligned device buffers
//   - POSIX_FADV_DONTNEED chunked UMA streaming from the safetensors shard into device memory
//   - safetensors tensor upload helper
//
// This header is included only by CUDA translation units (EG_ENABLE_CUDA=1). The host build uses
// cuda/eg_wht128_kernels_stub.cpp instead and never includes this file.
#pragma once

#if !defined(EG_ENABLE_CUDA) || !EG_ENABLE_CUDA
#error "cuda/eg_cuda_runtime.cuh requires a CUDA build (EG_ENABLE_CUDA=1)"
#endif

#include "eg_spark_runtime.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <cuda_runtime.h>

namespace eg {

inline void eg_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error (") + what + "): " +
                                 cudaGetErrorString(err));
    }
}

#define EG_CUDA_CHECK(expr) ::eg::eg_cuda_check((expr), #expr)

// ---------------------------------------------------------------------------
// Device capability query
// ---------------------------------------------------------------------------
struct EgDeviceInfo {
    int device_id = 0;
    std::string name;
    int sm_major = 0;
    int sm_minor = 0;
    std::string arch_label; // "sm_120" or "sm_121a"
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool is_blackwell_sm120 = false;
    bool is_dgx_spark_sm121a = false;
    bool unified_memory = false;
    bool supported = false;
};

inline EgDeviceInfo eg_query_device(int device_id) {
    EgDeviceInfo info;
    info.device_id = device_id;
    cudaDeviceProp prop{};
    EG_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    info.name = prop.name;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.is_blackwell_sm120 = (prop.major == 12 && prop.minor == 0);
    info.is_dgx_spark_sm121a = (prop.major == 12 && prop.minor == 1);
    info.unified_memory = (prop.integrated != 0);
    info.supported = info.is_blackwell_sm120 || info.is_dgx_spark_sm121a;
    if (info.is_blackwell_sm120) info.arch_label = "sm_120";
    else if (info.is_dgx_spark_sm121a) info.arch_label = "sm_121a";
    else info.arch_label = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    size_t free_b = 0, total_b = 0;
    EG_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    info.free_bytes = static_cast<uint64_t>(free_b);
    info.total_bytes = static_cast<uint64_t>(total_b);
    return info;
}

// ---------------------------------------------------------------------------
// 8,192-byte DMA-aligned device buffer
// ---------------------------------------------------------------------------
class EgAlignedDeviceBuffer {
public:
    EgAlignedDeviceBuffer() = default;
    ~EgAlignedDeviceBuffer() { reset(); }
    EgAlignedDeviceBuffer(const EgAlignedDeviceBuffer&) = delete;
    EgAlignedDeviceBuffer& operator=(const EgAlignedDeviceBuffer&) = delete;
    EgAlignedDeviceBuffer(EgAlignedDeviceBuffer&& other) noexcept
        : raw_(other.raw_), aligned_(other.aligned_), bytes_(other.bytes_) {
        other.raw_ = nullptr;
        other.aligned_ = nullptr;
        other.bytes_ = 0;
    }
    EgAlignedDeviceBuffer& operator=(EgAlignedDeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ = other.raw_;
            aligned_ = other.aligned_;
            bytes_ = other.bytes_;
            other.raw_ = nullptr;
            other.aligned_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    // Allocate `bytes` with at least `alignment`-byte alignment. cudaMalloc guarantees only 256 B,
    // so the raw allocation is padded and the returned pointer is aligned manually.
    void allocate(uint64_t bytes, uint64_t alignment = GeometryExpectation::kDmaAlignmentBytes) {
        reset();
        if (bytes == 0u) return;
        if (alignment < 256u) alignment = 256u;
        if ((alignment & (alignment - 1u)) != 0u) {
            throw std::runtime_error("EgAlignedDeviceBuffer alignment must be a power of two");
        }
        if (bytes > (1ULL << 42)) {
            throw std::runtime_error("EgAlignedDeviceBuffer allocation exceeds 4 TiB guard");
        }
        void* raw = nullptr;
        EG_CUDA_CHECK(cudaMalloc(&raw, static_cast<size_t>(bytes + alignment)));
        raw_ = raw;
        const uintptr_t p = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned = (p + static_cast<uintptr_t>(alignment) - 1u) &
                                  ~(static_cast<uintptr_t>(alignment) - 1u);
        aligned_ = reinterpret_cast<void*>(aligned);
        bytes_ = bytes;
    }

    void reset() noexcept {
        if (raw_ != nullptr) {
            (void)cudaFree(raw_);
        }
        raw_ = nullptr;
        aligned_ = nullptr;
        bytes_ = 0;
    }

    void* get() const noexcept { return aligned_; }
    uint64_t bytes() const noexcept { return bytes_; }
    bool valid() const noexcept { return aligned_ != nullptr && bytes_ > 0u; }

private:
    void* raw_ = nullptr;
    void* aligned_ = nullptr;
    uint64_t bytes_ = 0;
};

// ---------------------------------------------------------------------------
// POSIX_FADV_DONTNEED UMA streaming
// ---------------------------------------------------------------------------
// Streams byte ranges from a host file into device memory through a pinned 64 MiB staging slab.
// After each chunk is copied, POSIX_FADV_DONTNEED drops the page-cache pages so large weight
// loads do not evict the working set on DGX Spark GB10 unified-memory systems.
class UmaStreamer {
public:
    static constexpr uint64_t kDefaultChunkBytes = 64ULL * 1024ULL * 1024ULL;

    explicit UmaStreamer(uint64_t chunk_bytes = kDefaultChunkBytes)
        : chunk_bytes_(chunk_bytes == 0u ? kDefaultChunkBytes : chunk_bytes) {}
    ~UmaStreamer() { release_slab(); }
    UmaStreamer(const UmaStreamer&) = delete;
    UmaStreamer& operator=(const UmaStreamer&) = delete;

    void stream_file_to_device(const std::string& path, uint64_t file_offset, uint64_t bytes,
                               void* d_dst, cudaStream_t stream) {
        if (bytes == 0u) return;
        if (d_dst == nullptr) throw std::runtime_error("UmaStreamer null device destination");
        ensure_slab();
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw std::runtime_error("UmaStreamer open failed: " + path + ": " +
                                     std::strerror(errno));
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            const std::string err = std::strerror(errno);
            ::close(fd);
            throw std::runtime_error("UmaStreamer fstat failed: " + err);
        }
        if (file_offset > static_cast<uint64_t>(st.st_size) ||
            bytes > static_cast<uint64_t>(st.st_size) - file_offset) {
            ::close(fd);
            throw std::runtime_error("UmaStreamer range exceeds file size: " + path);
        }
        uint8_t* dst = static_cast<uint8_t*>(d_dst);
        uint64_t done = 0;
        try {
            while (done < bytes) {
                const size_t take =
                    static_cast<size_t>(std::min<uint64_t>(chunk_bytes_, bytes - done));
                const uint64_t abs = file_offset + done;
                pread_exact(fd, static_cast<uint8_t*>(slab_), take, static_cast<off_t>(abs));
#if defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(fd, static_cast<off_t>(abs), static_cast<off_t>(take),
                                      POSIX_FADV_DONTNEED);
                ++fadvise_calls_;
#endif
                EG_CUDA_CHECK(cudaMemcpyAsync(dst + done, slab_, take, cudaMemcpyHostToDevice,
                                              stream));
                // The staging slab is reused immediately, so wait for the copy to complete.
                EG_CUDA_CHECK(cudaStreamSynchronize(stream));
                done += take;
                ++chunks_;
            }
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
    }

    uint64_t chunk_bytes() const noexcept { return chunk_bytes_; }
    uint64_t chunks() const noexcept { return chunks_; }
    uint64_t fadvise_calls() const noexcept { return fadvise_calls_; }

private:
    static void pread_exact(int fd, uint8_t* dst, size_t bytes, off_t offset) {
        size_t got = 0;
        while (got < bytes) {
            const ssize_t n =
                ::pread(fd, dst + got, bytes - got, offset + static_cast<off_t>(got));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("UmaStreamer pread failed: ") +
                                         std::strerror(errno));
            }
            if (n == 0) throw std::runtime_error("UmaStreamer short read");
            got += static_cast<size_t>(n);
        }
    }

    void ensure_slab() {
        if (slab_ != nullptr) return;
        void* p = nullptr;
        EG_CUDA_CHECK(cudaMallocHost(&p, static_cast<size_t>(chunk_bytes_)));
        slab_ = p;
    }

    void release_slab() noexcept {
        if (slab_ != nullptr) {
            (void)cudaFreeHost(slab_);
            slab_ = nullptr;
        }
    }

    uint64_t chunk_bytes_ = kDefaultChunkBytes;
    void* slab_ = nullptr;
    uint64_t chunks_ = 0;
    uint64_t fadvise_calls_ = 0;
};

// Load one safetensors tensor into an 8,192-byte aligned device buffer. The caller owns the
// returned buffer; the device stream is synchronized per chunk by UmaStreamer.
inline std::unique_ptr<EgAlignedDeviceBuffer> eg_load_safetensors_tensor(
    const SafetensorsMetadata& md, const SafetensorsTensor& t, UmaStreamer& streamer,
    cudaStream_t stream) {
    if (t.end < t.begin || t.end > md.data_bytes) {
        throw std::runtime_error("tensor offsets exceed safetensors data region: " + t.name);
    }
    auto buf = std::make_unique<EgAlignedDeviceBuffer>();
    buf->allocate(t.bytes(), GeometryExpectation::kDmaAlignmentBytes);
    streamer.stream_file_to_device(md.path, md.data_start + t.begin, t.bytes(), buf->get(), stream);
    return buf;
}

} // namespace eg
