// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Hugging Face HTTP Range downloader for the Track 3 quantized checkpoint
// (kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4, single 550,965,824 B safetensors shard).
//
// Properties:
//   - Built into bin_net/ (never linked into the offline bin/ daemons).
//   - Uses only the `curl` binary via popen (no libcurl, no OpenSSL, no Python).
//   - Streams HTTP 206 byte ranges directly into --out-dir via pwrite; the default staging
//     directory is /dev/shm/eg_hf_stage.
//   - Never reads or writes the Hugging Face cache: hf_cache_dir_created = false.
//   - Forces HF_HUB_DISABLE_TELEMETRY=1 and HF_HUB_DISABLE_IMPLICIT_TOKEN=1 in the environment.
//   - Files land directly at their final path (no .part files); existing complete files are
//     skipped when their size matches.
//
// Usage: bin_net/eg_hf_pull [--repo R] [--revision V] [--out-dir DIR] [--workers N]
//                           [--range-mib N] [--filter SUBSTR] [--dry-run] [--json-out FILE]
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace {

struct RemoteFile {
    std::string path;
    uint64_t size = 0;
    std::string oid;
};

struct Options {
    std::string repo = "kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4";
    std::string revision = "main";
    std::string out_dir = "/dev/shm/eg_hf_stage";
    int workers = 8;
    int range_mib = 64;
    bool skip_existing = true;
    bool dry_run = false;
    std::string json_out;
    std::vector<std::string> filters;
};

std::string url_escape(const std::string& in) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '/' || c == '.' || c == '_' ||
                          c == '-' || c == '~';
        if (safe) {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[static_cast<size_t>(c >> 4)]);
            out.push_back(kHex[static_cast<size_t>(c & 0x0Fu)]);
        }
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"') o += "\\\"";
        else if (c == '\\') o += "\\\\";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else o.push_back(c);
    }
    return o;
}

bool curl_stdout(const std::string& url, std::string* out, int max_retries = 4) {
    for (int attempt = 0; attempt < max_retries; ++attempt) {
        const std::string cmd = "curl -fsSL --http2 --retry 2 --retry-delay 2 --connect-timeout 20 "
                                "--max-time 300 '" + url + "'";
        FILE* fp = ::popen(cmd.c_str(), "r");
        if (fp == nullptr) return false;
        std::string acc;
        char buf[1u << 16];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), fp)) > 0) acc.append(buf, n);
        const int rc = ::pclose(fp);
        if (rc == 0) {
            if (out != nullptr) *out = std::move(acc);
            return true;
        }
        std::this_thread::sleep_for(std::chrono::seconds(2 + attempt * 2));
    }
    return false;
}

bool write_all_at(int fd, const char* data, size_t len, uint64_t offset) {
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, data + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

// Stream one HTTP Range response directly into the destination file at `start`.
bool curl_range_to_file(const std::string& url, uint64_t start, uint64_t end_excl, int fd,
                        int max_retries = 6) {
    if (end_excl <= start) return true;
    const uint64_t expect = end_excl - start;
    for (int attempt = 0; attempt < max_retries; ++attempt) {
        char cmd[4096];
        std::snprintf(cmd, sizeof(cmd),
                      "curl -fsSL --http2 --retry 2 --retry-delay 2 --connect-timeout 20 --max-time 900 "
                      "-r %llu-%llu '%s'",
                      static_cast<unsigned long long>(start),
                      static_cast<unsigned long long>(end_excl - 1ULL), url.c_str());
        FILE* fp = ::popen(cmd, "r");
        if (fp == nullptr) return false;
        uint64_t got = 0;
        char buf[1u << 16];
        bool write_ok = true;
        while (got < expect) {
            const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(buf), expect - got));
            const size_t n = std::fread(buf, 1, want, fp);
            if (n == 0) break;
            if (!write_all_at(fd, buf, n, start + got)) {
                write_ok = false;
                break;
            }
            got += n;
        }
        const int rc = ::pclose(fp);
        if (rc == 0 && got == expect && write_ok) return true;
        std::this_thread::sleep_for(std::chrono::seconds(2 + attempt * 2));
    }
    return false;
}

// Minimal JSON field readers for the Hugging Face tree API response.
bool find_json_string(const std::string& obj, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    if (p >= obj.size() || obj[p] != '"') return false;
    ++p;
    out.clear();
    while (p < obj.size() && obj[p] != '"') {
        if (obj[p] == '\\' && p + 1 < obj.size()) {
            const char n = obj[++p];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(obj[p]);
        }
        ++p;
    }
    return true;
}

bool find_json_u64(const std::string& obj, const char* key, uint64_t& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = obj.find(pat);
    if (p == std::string::npos) return false;
    p = obj.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
    if (p >= obj.size() || obj[p] < '0' || obj[p] > '9') return false;
    uint64_t v = 0;
    while (p < obj.size() && obj[p] >= '0' && obj[p] <= '9') {
        v = v * 10u + static_cast<uint64_t>(obj[p] - '0');
        ++p;
    }
    out = v;
    return true;
}

// Extract the top-level array objects from the tree JSON.
bool parse_tree(const std::string& body, std::vector<RemoteFile>& out) {
    bool in_string = false;
    bool escape = false;
    int depth = 0;
    size_t obj_start = std::string::npos;
    for (size_t i = 0; i < body.size(); ++i) {
        const char c = body[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            ++depth;
            if (depth == 2) obj_start = i;
        } else if (c == '}') {
            if (depth == 2 && obj_start != std::string::npos) {
                const std::string obj = body.substr(obj_start, i - obj_start + 1);
                std::string type;
                RemoteFile f;
                if (find_json_string(obj, "type", type) && type == "file" &&
                    find_json_string(obj, "path", f.path) && find_json_u64(obj, "size", f.size)) {
                    (void)find_json_string(obj, "oid", f.oid);
                    if (!f.path.empty()) out.push_back(std::move(f));
                }
                obj_start = std::string::npos;
            }
            --depth;
        }
    }
    std::sort(out.begin(), out.end(), [](const RemoteFile& a, const RemoteFile& b) {
        return a.path < b.path;
    });
    return !out.empty();
}

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--repo R] [--revision V] [--out-dir D] [--workers N] [--range-mib N]\n"
        "          [--filter SUBSTR]... [--dry-run] [--json-out F]\n"
        "  --repo        Hugging Face repo id (default kapitoshkina-ai/EmbeddingGemma-Biomed-WHT128-HLUT4)\n"
        "  --revision    git revision (default main)\n"
        "  --out-dir     destination directory (default /dev/shm/eg_hf_stage)\n"
        "  --workers     parallel HTTP Range workers (default 8, max 64)\n"
        "  --range-mib   byte-range size in MiB (default 64, max 512)\n"
        "  --filter      repeatable path substring filter\n"
        "  --dry-run     enumerate the tree and print the plan without downloading\n"
        "  --json-out    write a machine-readable download receipt\n",
        argv0);
}

bool parse_args(int argc, char** argv, Options* o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (a == "--repo") o->repo = next("--repo");
        else if (a == "--revision") o->revision = next("--revision");
        else if (a == "--out-dir") o->out_dir = next("--out-dir");
        else if (a == "--workers") o->workers = std::atoi(next("--workers").c_str());
        else if (a == "--range-mib") o->range_mib = std::atoi(next("--range-mib").c_str());
        else if (a == "--filter") o->filters.push_back(next("--filter"));
        else if (a == "--dry-run") o->dry_run = true;
        else if (a == "--json-out") o->json_out = next("--json-out");
        else if (a == "--help" || a == "-h") { usage(argv[0]); std::exit(0); }
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return false;
        }
    }
    if (o->workers < 1) o->workers = 1;
    if (o->workers > 64) o->workers = 64;
    if (o->range_mib < 1) o->range_mib = 1;
    if (o->range_mib > 512) o->range_mib = 512;
    return true;
}

bool selected(const Options& o, const std::string& path) {
    if (o.filters.empty()) return true;
    for (const auto& f : o.filters) {
        if (path.find(f) != std::string::npos) return true;
    }
    return false;
}

std::string join_url(const Options& o, const std::string& relpath) {
    return "https://huggingface.co/" + o.repo + "/resolve/" + o.revision + "/" + url_escape(relpath);
}

struct Job {
    size_t file_idx = 0;
    uint64_t start = 0;
    uint64_t end = 0; // exclusive
};

struct FileResult {
    std::string path;
    uint64_t size = 0;
    uint64_t ranges = 0;
    std::string status = "pending";
};

} // namespace

int main(int argc, char** argv) {
    // Telemetry off, no implicit token use, no HF cache involvement.
    ::setenv("HF_HUB_DISABLE_TELEMETRY", "1", 1);
    ::setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1", 1);
    const bool hf_cache_dir_created = false;

    Options opt;
    if (!parse_args(argc, argv, &opt)) return 2;

    std::printf("[HF-PULL] repo=%s revision=%s out=%s workers=%d range=%d MiB "
                "HF_HUB_DISABLE_TELEMETRY=1 hf_cache_dir_created=false\n",
                opt.repo.c_str(), opt.revision.c_str(), opt.out_dir.c_str(), opt.workers,
                opt.range_mib);

    std::vector<RemoteFile> all;
    {
        const std::string url = "https://huggingface.co/api/models/" + opt.repo + "/tree/" +
                                opt.revision + "?recursive=true";
        std::string body;
        if (!curl_stdout(url, &body)) {
            std::fprintf(stderr, "failed to enumerate %s\n", url.c_str());
            return 1;
        }
        if (!parse_tree(body, all)) {
            std::fprintf(stderr, "tree JSON contained no files\n");
            return 1;
        }
    }
    std::vector<RemoteFile> files;
    uint64_t selected_bytes = 0;
    for (const auto& f : all) {
        if (selected(opt, f.path)) {
            files.push_back(f);
            selected_bytes += f.size;
        }
    }
    std::printf("[HF-PULL] tree files=%zu selected=%zu bytes=%llu\n", all.size(), files.size(),
                static_cast<unsigned long long>(selected_bytes));
    if (files.empty()) {
        std::fprintf(stderr, "no files matched the filters\n");
        return 1;
    }
    if (opt.dry_run) {
        for (const auto& f : files) {
            std::printf("[DRY-RUN] %s %llu\n", f.path.c_str(),
                        static_cast<unsigned long long>(f.size));
        }
        return 0;
    }

    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(opt.out_dir), ec);

    const uint64_t range_bytes = static_cast<uint64_t>(opt.range_mib) * 1024ULL * 1024ULL;
    std::vector<FileResult> results(files.size());
    std::vector<int> fds(files.size(), -1);
    std::vector<Job> jobs;
    for (size_t i = 0; i < files.size(); ++i) {
        results[i].path = files[i].path;
        results[i].size = files[i].size;
        const std::filesystem::path dest = std::filesystem::path(opt.out_dir) / files[i].path;
        std::error_code ec2;
        std::filesystem::create_directories(dest.parent_path(), ec2);
        const auto st = std::filesystem::status(dest, ec2);
        const uint64_t have = std::filesystem::is_regular_file(st)
                                  ? static_cast<uint64_t>(std::filesystem::file_size(dest, ec2))
                                  : 0u;
        if (opt.skip_existing && have == files[i].size) {
            results[i].status = "skipped_existing";
            std::printf("[HF-PULL] skip existing %s (%llu B)\n", files[i].path.c_str(),
                        static_cast<unsigned long long>(files[i].size));
            continue;
        }
        const int fd = ::open(dest.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) {
            std::fprintf(stderr, "cannot open %s: %s\n", dest.c_str(), std::strerror(errno));
            return 1;
        }
        if (::ftruncate(fd, static_cast<off_t>(files[i].size)) != 0) {
            std::fprintf(stderr, "ftruncate failed for %s: %s\n", dest.c_str(), std::strerror(errno));
            ::close(fd);
            return 1;
        }
        fds[i] = fd;
        results[i].status = "downloading";
        for (uint64_t off = 0; off < files[i].size; off += range_bytes) {
            Job j;
            j.file_idx = i;
            j.start = off;
            j.end = std::min<uint64_t>(files[i].size, off + range_bytes);
            jobs.push_back(j);
            results[i].ranges += 1u;
        }
        if (files[i].size == 0) results[i].status = "complete";
    }

    std::atomic<size_t> next_job{0};
    std::atomic<int> failures{0};
    std::atomic<uint64_t> bytes_done{0};
    std::mutex err_mu;
    std::vector<std::string> errors;
    const size_t nworkers = std::min<size_t>(static_cast<size_t>(opt.workers), std::max<size_t>(1, jobs.size()));
    std::vector<std::thread> pool;
    for (size_t w = 0; w < nworkers; ++w) {
        pool.emplace_back([&]() {
            for (;;) {
                const size_t idx = next_job.fetch_add(1);
                if (idx >= jobs.size()) break;
                const Job& j = jobs[idx];
                const std::string url = join_url(opt, files[j.file_idx].path);
                const bool ok = curl_range_to_file(url, j.start, j.end, fds[j.file_idx]);
                if (ok) {
                    bytes_done.fetch_add(j.end - j.start);
                } else {
                    failures.fetch_add(1);
                    std::lock_guard<std::mutex> lk(err_mu);
                    errors.push_back(files[j.file_idx].path + " range " + std::to_string(j.start) +
                                     "-" + std::to_string(j.end));
                }
            }
        });
    }
    for (auto& t : pool) t.join();
    for (size_t i = 0; i < files.size(); ++i) {
        if (fds[i] >= 0) {
            ::close(fds[i]);
            if (results[i].status == "downloading") {
                results[i].status = "complete";
            }
        }
    }

    std::printf("[HF-PULL] ranges=%zu bytes=%llu failures=%d\n", jobs.size(),
                static_cast<unsigned long long>(bytes_done.load()), failures.load());
    for (const auto& e : errors) std::fprintf(stderr, "[HF-PULL] failed: %s\n", e.c_str());

    if (!opt.json_out.empty()) {
        std::ofstream ofs(opt.json_out, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs << "{\n"
                << "  \"schema\": \"eg_hf_pull_receipt_v1\",\n"
                << "  \"repo\": \"" << json_escape(opt.repo) << "\",\n"
                << "  \"revision\": \"" << json_escape(opt.revision) << "\",\n"
                << "  \"out_dir\": \"" << json_escape(opt.out_dir) << "\",\n"
                << "  \"workers\": " << opt.workers << ",\n"
                << "  \"range_mib\": " << opt.range_mib << ",\n"
                << "  \"hf_hub_disable_telemetry\": true,\n"
                << "  \"hf_cache_dir_created\": " << (hf_cache_dir_created ? "true" : "false") << ",\n"
                << "  \"bytes_done\": " << bytes_done.load() << ",\n"
                << "  \"range_jobs\": " << jobs.size() << ",\n"
                << "  \"failures\": " << failures.load() << ",\n"
                << "  \"files\": [\n";
            for (size_t i = 0; i < results.size(); ++i) {
                ofs << "    {\"path\": \"" << json_escape(results[i].path) << "\", \"size\": "
                    << results[i].size << ", \"ranges\": " << results[i].ranges
                    << ", \"status\": \"" << json_escape(results[i].status) << "\"}"
                    << (i + 1 < results.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        }
    }
    return failures.load() == 0 ? 0 : 1;
}
