// SPDX-License-Identifier: Apache-2.0
// Host-side runtime services for the Track 3 Blackwell (SM120) / DGX Spark GB10 (SM121a) engine:
//   - quantized safetensors metadata parsing and geometry verification
//   - 550,965,824 B checkpoint / 8,192 B DMA-alignment checks
//   - POSIX_FADV_DONTNEED chunked streaming
//   - 180-minute Spot teardown watchdog (SIGTERM drain, never SIGKILL)
//   - deterministic memory accounting for RTX PRO 6000 Blackwell and DGX Spark GB10 UMA
// Pure C++17, no CUDA headers, no third-party dependencies.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace eg {

// ---------------------------------------------------------------------------
// Hardware profiles (informational; the CUDA backend verifies the live device)
// ---------------------------------------------------------------------------
struct HardwareProfile {
    const char* name;
    const char* isa;
    int sm_major;
    int sm_minor;
    uint64_t memory_bytes;
    bool unified_memory;
};

inline constexpr HardwareProfile kRtxPro6000Blackwell = {
    "NVIDIA RTX PRO 6000 Blackwell", "x86_64", 12, 0, 96ULL << 30, false};
inline constexpr HardwareProfile kDgxSparkGb10 = {
    "NVIDIA DGX Spark GB10", "aarch64", 12, 1, 128ULL << 30, true};

// ---------------------------------------------------------------------------
// Safetensors geometry
// ---------------------------------------------------------------------------
struct SafetensorsTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0; // relative to data_start
    uint64_t end = 0;
    uint64_t bytes() const noexcept { return end >= begin ? (end - begin) : 0u; }
};

struct SafetensorsMetadata {
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t header_bytes = 0;
    uint64_t data_start = 0; // 8 + header_bytes
    uint64_t data_bytes = 0; // file_bytes - data_start
    size_t num_tensors = 0;
    size_t text_layers = 0;
    size_t vision_layers = 0;
    bool has_audio_tensor = false;
    std::map<std::string, std::string> meta;
    std::vector<SafetensorsTensor> tensors;

    // Quantized payload / auxiliary byte accounting.
    uint64_t q8_payload = 0;
    uint64_t q8_scales = 0;
    uint64_t hlut6_payload = 0;
    uint64_t hlut6_scales = 0;
    uint64_t hlut4_payload = 0;
    uint64_t hlut4_scales = 0;
    uint64_t hlut4_codebook = 0;
    uint64_t base_bf16 = 0;
    uint64_t base_f32 = 0;
    size_t n_f32 = 0;
    size_t n_bf16 = 0;
    size_t n_i8 = 0;
    size_t n_u8 = 0;
    size_t n_q8 = 0;
    size_t n_hlut4 = 0;
    size_t n_hlut6 = 0;
    size_t n_codebooks = 0;
};

// Exact geometry of kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4 (v1.0.1 Q8-FFN promoted 565,121,600 B shard).
struct GeometryExpectation {
    static constexpr uint64_t kFileBytes = 565121600ULL;
    static constexpr uint64_t kHeaderBytes = 114680ULL;
    static constexpr uint64_t kDataStartBytes = 114688ULL; // 14 x 8,192 B DMA-aligned header end
    static constexpr uint64_t kDataBytes = 565006912ULL;   // file_bytes - data_start
    static constexpr uint64_t kDmaAlignmentBytes = 8192ULL;
    static constexpr uint64_t kTensorStartAlignBytes = 64ULL;
    static constexpr size_t kNumTensors = 1067;
    static constexpr size_t kTextLayers = 24;
    static constexpr size_t kVisionLayers = 16;
    static constexpr size_t kCanonicalGenes = 18080;
    static constexpr int kOutputDim = 768;
    static constexpr int kTrainedMrlShells[3] = {768, 512, 256};
    static constexpr int kRejectedMrlShell = 128;

    // Declared L1 packed compute-graph accounting (text 24L Q8-promoted + vision 16L HLUT4).
    static constexpr uint64_t kPackedTextBytes = 145620992ULL;
    static constexpr uint64_t kPackedVisionBytes = 85163072ULL;
    static constexpr uint64_t kPackedTotalBytes = 230784064ULL;

    // Safetensors payload / auxiliary sums for the text tower (all 24L projections in WHT128-Q8).
    static constexpr uint64_t kTextQ8PayloadBytes = 136314880ULL;
    static constexpr uint64_t kTextQ8ScalesBytes = 8519680ULL;
    static constexpr uint64_t kTextHlut6PayloadBytes = 0ULL;
    static constexpr uint64_t kTextHlut6ScalesBytes = 0ULL;
    static constexpr uint64_t kTextQuantPayloadAuxBytes = 144834560ULL;
    static constexpr uint64_t kTextPackedOverheadBytes = 786432ULL; // 24 x 32,768 B

    // Safetensors payload / auxiliary sums for the vision tower + mm.input_projection (hlut4).
    static constexpr uint64_t kVisionHlut4PayloadBytes = 75694080ULL;
    static constexpr uint64_t kVisionHlut4ScalesBytes = 9461760ULL;
    static constexpr uint64_t kVisionHlut4CodebookBytes = 7232ULL;

    static constexpr size_t kF32Tensors = 405;
    static constexpr size_t kBf16Tensors = 332;
    static constexpr size_t kI8Tensors = 217;
    static constexpr size_t kU8Tensors = 113;
    static constexpr size_t kQ8Tensors = 217;
    static constexpr size_t kHlut4Tensors = 113;
    static constexpr size_t kHlut6Tensors = 0;
    static constexpr size_t kCodebookTensors = 113;
};

struct CheckResult {
    bool ok = true;
    std::string error;
};

inline constexpr bool is_dma_aligned(uint64_t value, uint64_t alignment) noexcept {
    return alignment != 0u && (value % alignment) == 0u;
}

// Parse the safetensors header (8-byte little-endian header length + JSON header) and all
// tensor descriptors. Throws std::runtime_error on I/O errors or malformed headers.
SafetensorsMetadata parse_safetensors_metadata(const std::string& path);

// Verify the exact checkpoint geometry against GeometryExpectation. Returns the first violation.
CheckResult verify_checkpoint_geometry(const SafetensorsMetadata& md);

// ---------------------------------------------------------------------------
// POSIX_FADV_DONTNEED streaming
// ---------------------------------------------------------------------------
struct StreamStats {
    uint64_t bytes = 0;
    uint64_t chunks = 0;
    uint64_t fadvise_calls = 0;
};

// Drop read-ahead/page-cache residency for [offset, offset+bytes) after a streaming pass.
// Returns true when posix_fadvise reported success (or is unavailable at compile time).
bool advise_dontneed(const std::string& path, uint64_t offset, uint64_t bytes);

// Read an exact byte range with pread into a host buffer (throws on short read / I/O error).
std::vector<uint8_t> read_file_range(const std::string& path, uint64_t offset, uint64_t bytes,
                                     bool drop_cache);

// Stream [offset, offset+bytes) in fixed-size chunks. For every chunk the sink callback receives
// (data, size, absolute_offset). When drop_cache is true, POSIX_FADV_DONTNEED is issued for each
// chunk after the sink returns. The sink may return false to abort early.
StreamStats stream_file_chunks(const std::string& path, uint64_t offset, uint64_t bytes,
                               uint64_t chunk_bytes,
                               const std::function<bool(const uint8_t*, size_t, uint64_t)>& sink,
                               bool drop_cache = true);

// ---------------------------------------------------------------------------
// 180-minute Spot teardown watchdog
// ---------------------------------------------------------------------------
// After the deadline the watchdog raises SIGTERM for the process. The daemon's SIGTERM handler
// sets the stop flag and wakes the self-pipe, then drains active connections for 15 s and exits.
// The watchdog never sends SIGKILL.
class SpotWatchdog {
public:
    static constexpr int kDefaultSpotMinutes = 180;
    static constexpr uint64_t kDefaultTimeoutSeconds = uint64_t(kDefaultSpotMinutes) * 60u;

    explicit SpotWatchdog(uint64_t timeout_seconds = kDefaultTimeoutSeconds);
    ~SpotWatchdog();
    SpotWatchdog(const SpotWatchdog&) = delete;
    SpotWatchdog& operator=(const SpotWatchdog&) = delete;

    void arm();
    void disarm();
    bool armed() const noexcept;
    bool expired() const noexcept;
    uint64_t timeout_seconds() const noexcept { return timeout_seconds_; }
    uint64_t remaining_seconds() const;

private:
    void run();

    uint64_t timeout_seconds_ = kDefaultTimeoutSeconds;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    std::chrono::steady_clock::time_point deadline_{};
    bool armed_ = false;
    bool disarm_ = false;
    bool expired_ = false;
};

// ---------------------------------------------------------------------------
// Memory accounting
// ---------------------------------------------------------------------------
struct MemoryAccounting {
    uint64_t checkpoint_bytes = GeometryExpectation::kFileBytes;
    uint64_t packed_graph_bytes = GeometryExpectation::kPackedTotalBytes;
    uint64_t staging_chunk_bytes = 64ULL * 1024ULL * 1024ULL;
    uint64_t activation_budget_bytes = 1ULL << 30; // fixed, deterministic planning budget
    uint64_t device_resident_bytes = 0;            // packed graph + staging + activation budget
    uint64_t uma_resident_bytes = 0;               // device_resident + safetensors checkpoint bytes
    uint64_t rtx_pro_6000_vram_bytes = kRtxPro6000Blackwell.memory_bytes;
    uint64_t dgx_spark_gb10_uma_bytes = kDgxSparkGb10.memory_bytes;
    uint64_t rtx_pro_6000_headroom_bytes = 0;
    uint64_t dgx_spark_gb10_headroom_bytes = 0;
    bool rtx_pro_6000_fits = false;
    bool dgx_spark_gb10_fits = false;
    uint64_t host_total_bytes = 0;
    uint64_t host_available_bytes = 0;
};

uint64_t host_total_memory_bytes() noexcept;
uint64_t host_available_memory_bytes() noexcept;
MemoryAccounting compute_memory_accounting();
std::string memory_accounting_json(const MemoryAccounting& a);

} // namespace eg
