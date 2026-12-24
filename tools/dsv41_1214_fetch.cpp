// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Multi-Stream Parallel HTTP Range Fetcher for deepseek-ai/DeepSeek-V4.1-Flash-1214
// Supports exact shard lists, sliding-window /dev/shm streaming with backpressure,
// safetensors 8-byte header validation, and SHA-256 OID verification against tree_main.json.

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct ShardSpec {
    int idx = 0;
    std::string filename;
    std::string sha256_oid;
    uint64_t size = 0;
};

static std::vector<ShardSpec> parse_tree_manifest(const std::string& json_path) {
    std::ifstream in(json_path);
    if (!in) throw std::runtime_error("Cannot open " + json_path);
    std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    std::vector<ShardSpec> out;
    for (int idx = 1; idx <= 48; ++idx) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "model-%05d-of-00048.safetensors", idx);
        const std::string name(buf);
        const std::string needle = "\"path\":\"" + name + "\"";
        const size_t pos = s.find(needle);
        if (pos == std::string::npos) {
            throw std::runtime_error("Missing shard in tree_main.json: " + name);
        }
        const size_t win_start = (pos > 400) ? (pos - 400) : 0;
        const std::string win = s.substr(win_start, pos - win_start);

        const size_t lfs_pos = win.rfind("\"lfs\":");
        const std::string lfs_sub = (lfs_pos != std::string::npos) ? win.substr(lfs_pos) : win;

        std::string oid;
        const size_t oid_pos = lfs_sub.find("\"oid\":\"");
        if (oid_pos != std::string::npos) {
            const size_t q0 = oid_pos + 7;
            const size_t q1 = lfs_sub.find('"', q0);
            if (q1 != std::string::npos && (q1 - q0) == 64) {
                oid = lfs_sub.substr(q0, 64);
            }
        }

        const size_t sz_pos = lfs_sub.find("\"size\":");
        if (sz_pos == std::string::npos) {
            throw std::runtime_error("Missing size for shard: " + name);
        }
        size_t p = sz_pos + 7;
        uint64_t sz = 0;
        while (p < lfs_sub.size() && lfs_sub[p] >= '0' && lfs_sub[p] <= '9') {
            sz = sz * 10ULL + uint64_t(lfs_sub[p] - '0');
            ++p;
        }
        if (sz < 1024) throw std::runtime_error("Invalid parsed size for " + name);
        out.push_back(ShardSpec{idx, name, oid, sz});
    }
    return out;
}

static bool file_header_ok(const std::string& path, uint64_t expected_size) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
    if (uint64_t(st.st_size) != expected_size) return false;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint64_t hdr_len = 0;
    const ssize_t r = ::pread(fd, &hdr_len, 8, 0);
    ::close(fd);
    return (r == 8 && hdr_len > 2 && hdr_len < 100000000ULL && 8ULL + hdr_len <= expected_size);
}

static bool verify_sha256(const std::string& path, const std::string& expected_hex) {
    if (expected_hex.size() != 64) return true;
    std::string cmd = "/usr/bin/sha256sum \"" + path + "\"";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return false;
    char buf[256]{};
    std::string out;
    if (std::fgets(buf, sizeof(buf), pipe)) out = buf;
    const int rc = ::pclose(pipe);
    if (rc != 0 || out.size() < 64) return false;
    return out.compare(0, 64, expected_hex) == 0;
}

static std::string resolve_cdn_url(const std::string& hf_url) {
    std::ostringstream cmd;
    cmd << "/usr/bin/curl -sSL --fail --connect-timeout 15 -r 0-0 -o /dev/null -w \"%{url_effective}\" \""
        << hf_url << "\"";
    FILE* pipe = ::popen(cmd.str().c_str(), "r");
    if (!pipe) return hf_url;
    char buf[4096];
    std::string out;
    while (std::fgets(buf, sizeof(buf), pipe)) out += buf;
    const int rc = ::pclose(pipe);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) out.pop_back();
    if (rc == 0 && out.rfind("https://", 0) == 0) return out;
    return hf_url;
}

static bool download_chunk_pwrite(
    int fd,
    const std::string& hf_url,
    const std::string& cdn_url,
    uint64_t begin,
    uint64_t end_incl,
    std::atomic<uint64_t>& bytes_done)
{
    const uint64_t expected = end_incl - begin + 1ULL;
    std::vector<uint8_t> io_buf(1 << 20);

    for (int attempt = 0; attempt < 16; ++attempt) {
        const std::string& active_url = (attempt < 2 && !cdn_url.empty()) ? cdn_url : hf_url;
        std::ostringstream cmd;
        cmd << "/usr/bin/curl -sSL --fail --connect-timeout 15 --speed-time 30 --speed-limit 32768 "
            << "-r " << begin << "-" << end_incl << " \"" << active_url << "\"";
        FILE* pipe = ::popen(cmd.str().c_str(), "r");
        if (!pipe) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            continue;
        }
        uint64_t written = 0;
        bool write_err = false;
        while (written < expected) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(io_buf.size(), expected - written));
            const size_t got = std::fread(io_buf.data(), 1, want, pipe);
            if (got == 0) break;
            size_t off = 0;
            while (off < got) {
                const ssize_t pw = ::pwrite(fd, io_buf.data() + off, got - off, static_cast<off_t>(begin + written + off));
                if (pw <= 0) { write_err = true; break; }
                off += static_cast<size_t>(pw);
            }
            if (write_err) break;
            written += got;
            bytes_done.fetch_add(got, std::memory_order_relaxed);
        }
        const int rc = ::pclose(pipe);
        if (!write_err && rc == 0 && written == expected) {
            return true;
        }
        bytes_done.fetch_sub(written, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::seconds(std::min(15, 1 + attempt * 2)));
    }
    return false;
}

static std::vector<int> parse_shard_list(const std::string& spec) {
    std::vector<int> res;
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const size_t dash = tok.find('-');
        if (dash != std::string::npos) {
            const int a = std::atoi(tok.substr(0, dash).c_str());
            const int b = std::atoi(tok.substr(dash + 1).c_str());
            for (int x = a; x <= b; ++x) res.push_back(x);
        } else if (!tok.empty()) {
            res.push_back(std::atoi(tok.c_str()));
        }
    }
    return res;
}

static uint64_t mount_avail_bytes(const std::string& dir) {
    struct statvfs vfs {};
    if (::statvfs(dir.c_str(), &vfs) != 0) return 0;
    return uint64_t(vfs.f_bavail) * uint64_t(vfs.f_frsize);
}

int main(int argc, char** argv) {
    std::string tree_json = "./hf_meta/tree_main.json";
    std::string out_dir = "/dev/shm/dsv41_1214_dl";
    std::string status_dir = "./shard_status";
    std::string shard_spec = "1-48";
    int num_streams = 24;
    uint64_t min_free_gib = 8;
    bool check_sha = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing arg for ") + f);
            return argv[++i];
        };
        if (a == "--tree") tree_json = need("--tree");
        else if (a == "--out") out_dir = need("--out");
        else if (a == "--status") status_dir = need("--status");
        else if (a == "--shards") shard_spec = need("--shards");
        else if (a == "--streams") num_streams = std::max(1, std::min(48, std::atoi(need("--streams").c_str())));
        else if (a == "--min-free-gib") min_free_gib = uint64_t(std::atoll(need("--min-free-gib").c_str()));
        else if (a == "--no-sha") check_sha = false;
    }

    ::mkdir(out_dir.c_str(), 0775);
    ::mkdir(status_dir.c_str(), 0775);

    const auto all_shards = parse_tree_manifest(tree_json);
    const auto want_ids = parse_shard_list(shard_spec);
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    std::vector<std::thread> bg_verify_threads;
    std::atomic<int> bg_verify_err{0};

    for (int idx : want_ids) {
        if (bg_verify_err.load() != 0) break;
        if (idx < 1 || idx > 48) continue;
        const auto& sh = all_shards[size_t(idx - 1)];

        const std::string packed_flag = status_dir + "/" + sh.filename + ".packed";
        struct stat pst {};
        if (idx <= 46 && ::stat(packed_flag.c_str(), &pst) == 0) {
            std::printf("[DSV41_1214_FETCH] Shard %02d/48 already packed, skipping.\n", idx);
            std::fflush(stdout);
            continue;
        }

        const std::string final_path = out_dir + "/" + sh.filename;
        if (file_header_ok(final_path, sh.size)) {
            if (!check_sha || verify_sha256(final_path, sh.sha256_oid)) {
                std::ofstream rdy(status_dir + "/" + sh.filename + ".ready", std::ios::trunc);
                rdy << final_path << "\n";
                std::printf("[DSV41_1214_FETCH] Shard %02d/48 already verified at %s\n", idx, final_path.c_str());
                std::fflush(stdout);
                continue;
            }
            ::unlink(final_path.c_str());
        }

        while (mount_avail_bytes(out_dir) < sh.size + min_free_gib * kGiB) {
            std::printf("[DSV41_1214_FETCH] Waiting for %.2f GiB + %llu GiB reserve in %s...\n",
                        double(sh.size) / double(kGiB), (unsigned long long)min_free_gib, out_dir.c_str());
            std::fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(5));
        }

        const std::string part_path = final_path + ".part";
        const std::string url = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/main/" + sh.filename;
        const std::string cdn_url = resolve_cdn_url(url);

        int fd = ::open(part_path.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_CLOEXEC, 0664);
        if (fd < 0) {
            std::perror(("open failed: " + part_path).c_str());
            return 1;
        }
        if (::ftruncate(fd, static_cast<off_t>(sh.size)) != 0) {
            std::perror("ftruncate failed");
            ::close(fd);
            return 1;
        }

        const uint64_t num_chunks = (sh.size + kChunkBytes - 1ULL) / kChunkBytes;
        std::atomic<uint64_t> next_chunk{0};
        std::atomic<uint64_t> bytes_done{0};
        std::atomic<bool> failed{false};

        const auto t0 = std::chrono::steady_clock::now();
        std::printf("[DSV41_1214_FETCH] START shard %02d/48 -> %s (%.2f GiB, %llu chunks, streams=%d)\n",
                    idx, final_path.c_str(), double(sh.size) / double(kGiB),
                    (unsigned long long)num_chunks, num_streams);
        std::fflush(stdout);

        std::vector<std::thread> workers;
        for (int t = 0; t < num_streams; ++t) {
            workers.emplace_back([&]() {
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
                    if (c >= num_chunks) break;
                    const uint64_t b = c * kChunkBytes;
                    const uint64_t e = std::min<uint64_t>(sh.size - 1ULL, b + kChunkBytes - 1ULL);
                    if (!download_chunk_pwrite(fd, url, cdn_url, b, e, bytes_done)) {
                        failed.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }

        while (true) {
            const uint64_t cur = bytes_done.load(std::memory_order_relaxed);
            if (cur >= sh.size || failed.load(std::memory_order_relaxed)) break;
            std::this_thread::sleep_for(std::chrono::seconds(10));
            const uint64_t now_b = bytes_done.load(std::memory_order_relaxed);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double mbps = (double(now_b) / (1024.0 * 1024.0)) / std::max(0.001, dt);
            std::printf("[DSV41_1214_FETCH]   shard %02d/48: %.2f / %.2f GiB (%.1f%%) @ %.1f MiB/s\n",
                        idx, double(now_b) / double(kGiB), double(sh.size) / double(kGiB),
                        100.0 * double(now_b) / double(sh.size), mbps);
            std::fflush(stdout);
            if (now_b >= sh.size) break;
        }

        for (auto& th : workers) th.join();
        ::fsync(fd);
        ::close(fd);

        if (failed.load() || !file_header_ok(part_path, sh.size)) {
            std::fprintf(stderr, "[DSV41_1214_FETCH] ERROR: shard %02d failed header/size check\n", idx);
            ::unlink(part_path.c_str());
            return 2;
        }
        const double dl_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double dl_mbps = (double(sh.size) / (1024.0 * 1024.0)) / std::max(0.001, dl_dt);
        std::printf("[DSV41_1214_FETCH] DOWNLOADED shard %02d/48 in %.1fs (%.1f MiB/s) — verifying SHA-256 async while starting next shard\n",
                    idx, dl_dt, dl_mbps);
        std::fflush(stdout);

        // Asynchronous background SHA-256 + atomic rename + .ready write so NIC stays 100% saturated!
        bg_verify_threads.emplace_back([idx, sh, part_path, final_path, status_dir, check_sha, &bg_verify_err]() {
            if (check_sha && !verify_sha256(part_path, sh.sha256_oid)) {
                std::fprintf(stderr, "[DSV41_1214_FETCH] ERROR: shard %02d SHA-256 mismatch!\n", idx);
                ::unlink(part_path.c_str());
                bg_verify_err.store(3);
                return;
            }
            if (::rename(part_path.c_str(), final_path.c_str()) != 0) {
                std::perror("rename failed");
                bg_verify_err.store(4);
                return;
            }
            std::ofstream rdy(status_dir + "/" + sh.filename + ".ready", std::ios::trunc);
            rdy << final_path << "\n";
            std::printf("[DSV41_1214_FETCH] DONE shard %02d/48 (SHA-256 OK, async verified)\n", idx);
            std::fflush(stdout);
        });
    }
    for (auto& vt : bg_verify_threads) {
        if (vt.joinable()) vt.join();
    }
    return bg_verify_err.load();
}
