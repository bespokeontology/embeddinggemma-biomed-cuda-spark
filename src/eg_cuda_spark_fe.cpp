// SPDX-License-Identifier: Apache-2.0
// Track 3 hardened loopback HTTP/1.1 microservice (127.0.0.1:8058) for google/embeddinggemma-biomed
// on Blackwell SM120 (RTX PRO 6000) and DGX Spark GB10 SM121a.
//
// Endpoints: GET /healthz, POST /v1/embeddings, POST /v1/kolmogorov_audit, POST /v1/ingest,
//            POST /v1/shutdown
// Guard contract (identical to the bare-metal frontend):
//   - 127.0.0.1 loopback only; zero outbound sockets
//   - bounded bodies: 8 MiB embed / 512 MiB ingest, enforced for Content-Length AND cumulative
//     chunked bodies -> HTTP 413
//   - strict Content-Length parsing: negative, sign, junk and 64-bit overflow -> HTTP 400
//   - 300 s socket timeouts
//   - pre-response structured HTTP 400 JSON for untrained dim 128, seq_len > 8192, empty input
//   - active-connection registry + async-signal-safe self-pipe + SIGTERM / /v1/shutdown 15 s drain
//   - --ca-statutory-headers opt-in, false by default
//   - allow_special = false policy constant for untrusted BPE inputs
//   - -0.0f -> +0.0f canonicalization before serialization / norm / audit
//   - FP16 activations banned; no CPU neural fallback
//
// Host build (EG_ENABLE_CUDA=0) links the stub CUDA backend and refuses to serve. Only
// `--self-test-guards` runs without an accelerator.
#include "eg_cuda_backend.hpp"
#include "eg_http_guards.hpp"
#include "eg_image.hpp"
#include "eg_spark_runtime.hpp"
#include "eg_stats.hpp"
#include "eg_sc_canonical_serializer.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(EG_ENABLE_CUDA) && EG_ENABLE_CUDA
#define EG_FE_CUDA_BUILD 1
#else
#define EG_FE_CUDA_BUILD 0
#endif

namespace {

volatile sig_atomic_t g_stop = 0;
volatile sig_atomic_t g_sigpipe_w = -1;

[[maybe_unused]] void handle_sig(int) {
    g_stop = 1;
    // Async-signal-safe wakeup: single byte write to a non-blocking self-pipe.
    if (g_sigpipe_w >= 0) {
        const char c = 1;
        const ssize_t n = ::write(static_cast<int>(g_sigpipe_w), &c, 1);
        (void)n;
    }
}

// ---------------------------------------------------------------------------
// Minimal strict JSON helpers (no external dependencies)
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:   o.push_back(c); break;
        }
    }
    return o;
}

bool extract_json_string(const std::string& body, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '"') return false;
    ++p;
    out.clear();
    while (p < body.size() && body[p] != '"') {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char n = body[++p];
            if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(body[p]);
        }
        ++p;
    }
    return true;
}

bool extract_json_int(const std::string& body, const std::string& key, int& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || (!std::isdigit(static_cast<unsigned char>(body[p])) && body[p] != '-')) return false;
    out = std::atoi(body.c_str() + p);
    return true;
}

bool extract_json_string_array(const std::string& body, const std::string& key, std::vector<std::string>& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == ']') break;
        if (body[p] != '"') return false;
        ++p;
        std::string s;
        while (p < body.size() && body[p] != '"') {
            if (body[p] == '\\' && p + 1 < body.size()) {
                char n = body[++p];
                if (n == 'n') s.push_back('\n');
                else if (n == 'r') s.push_back('\r');
                else if (n == 't') s.push_back('\t');
                else s.push_back(n);
            } else s.push_back(body[p]);
            ++p;
        }
        if (p < body.size() && body[p] == '"') ++p;
        out.push_back(std::move(s));
    }
    return true;
}

bool extract_json_double_array(const std::string& body, const std::string& key, std::vector<double>& out) {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
    if (p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == ']') break;
        char* endp = nullptr;
        double v = std::strtod(body.c_str() + p, &endp);
        if (endp == body.c_str() + p) break;
        out.push_back(v);
        p = static_cast<size_t>(endp - body.c_str());
    }
    return !out.empty();
}

bool extract_sc_counts_obj(const std::string& body, std::vector<eg::ScGeneCount>& out) {
    const std::string pat = "\"single_cell_counts\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find('{', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == '}') break;
        if (body[p] != '"') break;
        ++p;
        std::string g;
        while (p < body.size() && body[p] != '"') g.push_back(body[p++]);
        if (p < body.size()) ++p;
        p = body.find(':', p);
        if (p == std::string::npos) break;
        ++p;
        char* endp = nullptr;
        double v = std::strtod(body.c_str() + p, &endp);
        if (endp == body.c_str() + p) break;
        out.push_back({g, v});
        p = static_cast<size_t>(endp - body.c_str());
    }
    return true;
}

void write_all(int fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

void send_http_json(int fd, int code, const char* status, const std::string& body,
                    bool ca_statutory_headers = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
    if (ca_statutory_headers) {
        oss << "X-CA-AB3030-Human-Review-Required: true\r\n"
            << "X-CA-AB489-Licensed-Practitioner: false\r\n"
            << "X-CA-SB1120-Autonomous-Denial-Prohibited: true\r\n"
            << "X-CA-NonHuman-Automated-System: true\r\n"
            << "X-CA-EO-N16-26-Audit-Mode: offline-local-127.0.0.1\r\n"
            << "X-Federal-EO-14363-Genesis-Provenance: verified\r\n";
    }
    oss << "Connection: close\r\n\r\n" << body;
    write_all(fd, oss.str());
}

void append_vec_json(std::ostringstream& oss, const std::vector<float>& v) {
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ",";
        // IEEE-754 canonicalization: -0.0f is always emitted as +0.0f.
        oss << eg::guard::canonicalize_f32(v[i]);
    }
    oss << "]";
}

// ---------------------------------------------------------------------------
// Service state
// ---------------------------------------------------------------------------
struct ServiceState {
    std::string backend_name = "cuda_auto";
    int device_id = 0;
    bool ca_statutory_headers = false;
    eg::ScCanonicalSerializer sc;
    std::unique_ptr<eg::CudaBackend> backend;
    std::mutex mu;
    std::atomic<uint64_t> req_count{0};
    eg::guard::ConnectionRegistry registry;

    eg::EmbeddingOutput encode_text(const std::string& text, int max_len) {
        std::lock_guard<std::mutex> lk(mu);
        if (!backend || !backend->available()) {
            throw std::runtime_error("cuda_backend_not_initialized_cpu_fallback_banned");
        }
        return backend->encode_text(text, max_len);
    }

    eg::EmbeddingOutput encode_multimodal(const std::string& text,
                                          const std::vector<eg::PreparedVisionInput>& imgs,
                                          int max_len) {
        std::lock_guard<std::mutex> lk(mu);
        if (!backend || !backend->available()) {
            throw std::runtime_error("cuda_backend_not_initialized_cpu_fallback_banned");
        }
        return backend->encode_multimodal(text, imgs, max_len);
    }
};

struct ParsedRequest {
    std::string method;
    std::string path;
    std::string body;
    bool chunked = false;
    size_t content_length = 0;
};

// Read request line + headers, then bounded body (Content-Length OR cumulative chunked).
// Returns true on success; on failure sets err_code/err_body (structured JSON).
bool read_request(int cfd, ParsedRequest& out, int& err_code, std::string& err_body) {
    std::string raw;
    raw.reserve(8192);
    char buf[8192];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        if (raw.size() > eg::guard::kMaxHeaderBytes) {
            err_code = 431;
            err_body = "{\"error\":\"headers_exceed_64KiB_limit\"}";
            return false;
        }
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                err_code = 408;
                err_body = "{\"error\":\"socket_timeout_300s\"}";
            } else {
                err_code = 400;
                err_body = "{\"error\":\"recv_failed\"}";
            }
            return false;
        }
        if (n == 0) {
            err_code = 400;
            err_body = "{\"error\":\"malformed_http_eof\"}";
            return false;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > eg::guard::kMaxHeaderBytes) {
            err_code = 431;
            err_body = "{\"error\":\"headers_exceed_64KiB_limit\"}";
            return false;
        }
    }

    const std::string head = raw.substr(0, header_end);
    const std::string first_line = head.substr(0, head.find("\r\n"));
    {
        std::istringstream fl(first_line);
        fl >> out.method >> out.path;
    }
    if (out.method.empty() || out.path.empty()) {
        err_code = 400;
        err_body = "{\"error\":\"malformed_request_line\"}";
        return false;
    }

    // Parse framing headers (case-insensitive names).
    bool has_cl = false, has_te = false;
    std::string cl_raw, te_raw;
    {
        std::istringstream hs(head);
        std::string line;
        std::getline(hs, line); // skip request line
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string name = line.substr(0, colon);
            std::string val = line.substr(colon + 1);
            for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (name == "content-length") { has_cl = true; cl_raw = val; }
            else if (name == "transfer-encoding") { has_te = true; te_raw = val; }
        }
    }
    if (has_cl && has_te) {
        err_code = 400;
        err_body = "{\"error\":\"conflicting_content_length_and_transfer_encoding\"}";
        return false;
    }

    const size_t limit = (out.path == "/v1/ingest") ? eg::guard::kMaxIngestBody : eg::guard::kMaxEmbedBody;
    const std::string rest = raw.substr(header_end + 4);

    if (has_te) {
        std::string te_low = te_raw;
        for (char& c : te_low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (te_low.find("chunked") == std::string::npos) {
            err_code = 400;
            err_body = "{\"error\":\"unsupported_transfer_encoding\"}";
            return false;
        }
        out.chunked = true;
        eg::guard::ChunkedDecoder dec(limit);
        std::string body;
        const eg::guard::ParseStatus st0 = dec.feed(rest.data(), rest.size(), body);
        if (st0 == eg::guard::ParseStatus::TooLarge) {
            err_code = 413;
            err_body = "{\"error\":\"chunked_body_exceeds_limit\"}";
            return false;
        }
        if (st0 == eg::guard::ParseStatus::Invalid) {
            err_code = 400;
            err_body = "{\"error\":\"malformed_chunked_body\"}";
            return false;
        }
        while (!dec.complete()) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) {
                err_code = (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) ? 408 : 400;
                err_body = (err_code == 408) ? "{\"error\":\"socket_timeout_300s\"}"
                                             : "{\"error\":\"truncated_chunked_body\"}";
                return false;
            }
            const eg::guard::ParseStatus sp = dec.feed(buf, static_cast<size_t>(n), body);
            if (sp == eg::guard::ParseStatus::TooLarge) {
                err_code = 413;
                err_body = "{\"error\":\"chunked_body_exceeds_limit\"}";
                return false;
            }
            if (sp == eg::guard::ParseStatus::Invalid) {
                err_code = 400;
                err_body = "{\"error\":\"malformed_chunked_body\"}";
                return false;
            }
        }
        out.body = std::move(body);
        return true;
    }

    if (has_cl) {
        size_t cl = 0;
        const eg::guard::ParseStatus ps = eg::guard::parse_content_length(cl_raw, limit, cl);
        if (ps == eg::guard::ParseStatus::Invalid) {
            err_code = 400;
            err_body = "{\"error\":\"invalid_content_length\"}";
            return false;
        }
        if (ps == eg::guard::ParseStatus::TooLarge) {
            err_code = 413;
            err_body = "{\"error\":\"body_exceeds_limit\"}";
            return false;
        }
        out.content_length = cl;
        while (raw.size() < header_end + 4 + cl) {
            const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) {
                err_code = (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) ? 408 : 400;
                err_body = (err_code == 408) ? "{\"error\":\"socket_timeout_300s\"}"
                                             : "{\"error\":\"truncated_body\"}";
                return false;
            }
            raw.append(buf, static_cast<size_t>(n));
        }
        out.body = raw.substr(header_end + 4, cl);
        return true;
    }

    // No framing headers: body is empty (extra bytes are rejected as malformed).
    if (!rest.empty()) {
        err_code = 400;
        err_body = "{\"error\":\"unexpected_body_without_framing\"}";
        return false;
    }
    out.body.clear();
    return true;
}

// Pre-response request classification for /v1/embeddings (shared by handler and self-test).
struct EmbedClassification {
    int dim = 768;
    int max_seq_len = 8192;
    int max_soft_tokens = 280;
    std::vector<eg::ScGeneCount> sc_counts;
    std::vector<std::string> img_paths;
    std::vector<std::string> inputs;
    std::string single;
    bool has_input = false;
    bool empty_input = false;
    bool has_sc = false;
    bool has_imgs = false;
    bool has_arr = false;
    bool has_single = false;
    eg::guard::EmbedRequestCheck check;
};

EmbedClassification classify_embed_body(const std::string& body) {
    EmbedClassification c;
    (void)extract_json_int(body, "dimensions", c.dim);
    if (!extract_json_int(body, "max_seq_len", c.max_seq_len)) {
        (void)extract_json_int(body, "seq_len", c.max_seq_len);
    }
    (void)extract_json_int(body, "max_soft_tokens", c.max_soft_tokens);
    c.has_sc = extract_sc_counts_obj(body, c.sc_counts);
    c.has_imgs = extract_json_string_array(body, "image_paths", c.img_paths) && !c.img_paths.empty();
    c.has_arr = extract_json_string_array(body, "input", c.inputs);
    c.has_single = extract_json_string(body, "input", c.single);
    if (c.has_sc) {
        c.has_input = true;
        c.empty_input = c.sc_counts.empty();
    } else if (c.has_imgs) {
        c.has_input = true;
        c.empty_input = false;
    } else if (c.has_arr) {
        c.has_input = true;
        c.empty_input = c.inputs.empty();
        for (const auto& s : c.inputs) if (s.empty()) c.empty_input = true;
    } else if (c.has_single) {
        c.has_input = true;
        c.empty_input = c.single.empty();
    }
    c.check = eg::guard::check_embed_request(c.dim, c.max_seq_len, c.has_input, c.empty_input);
    return c;
}

void send_embed_validation_error(int cfd, bool ca_statutory_headers, const std::string& error) {
    if (error == "untrained_matryoshka_dim") {
        send_http_json(cfd, 400, "Bad Request",
                       "{\"error\":\"untrained_matryoshka_dim\",\"allowed\":[768,512,256]}",
                       ca_statutory_headers);
    } else if (error == "seq_len_exceeds_8192") {
        send_http_json(cfd, 400, "Bad Request",
                       "{\"error\":\"seq_len_exceeds_8192\",\"max_seq_len\":8192}",
                       ca_statutory_headers);
    } else {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":\"empty_input\"}",
                       ca_statutory_headers);
    }
}

[[maybe_unused]] void handle_client(int cfd, ServiceState* st) {
    eg::guard::apply_socket_timeout(cfd, eg::guard::kSocketTimeoutSec);

    ParsedRequest req;
    int err_code = 400;
    std::string err_body;
    if (!read_request(cfd, req, err_code, err_body)) {
        send_http_json(cfd, err_code,
                       (err_code == 413) ? "Payload Too Large" :
                       (err_code == 431) ? "Request Header Fields Too Large" :
                       (err_code == 408) ? "Request Timeout" : "Bad Request",
                       err_body, st->ca_statutory_headers);
        ::close(cfd);
        return;
    }
    const std::string& method = req.method;
    const std::string& path = req.path;
    const std::string& body = req.body;
    st->req_count.fetch_add(1);

    if (method == "GET" && path == "/healthz") {
        const eg::MemoryAccounting mem = eg::compute_memory_accounting();
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"model\":\"google/embeddinggemma-biomed\","
            << "\"backend\":\"" << json_escape(st->backend ? st->backend->backend_name() : "none") << "\","
            << "\"cuda_build\":" << (EG_FE_CUDA_BUILD ? "true" : "false") << ","
            << "\"backend_available\":" << ((st->backend && st->backend->available()) ? "true" : "false") << ","
            << "\"device\":" << st->device_id
            << ",\"device_summary\":\"" << json_escape(st->backend ? st->backend->device_summary() : "none") << "\""
            << ",\"trained_mrl_shells\":[768,512,256],\"untrained_mrl_rejected\":[128],"
            << "\"fp16_activations_banned\":true,\"cpu_neural_fallback_banned\":true,"
            << "\"audio_tower_stripped\":true,\"vision_enabled\":true,"
            << "\"canonical_genes\":" << st->sc.num_canonical_genes()
            << ",\"ca_statutory_headers\":" << (st->ca_statutory_headers ? "true" : "false")
            << ",\"allow_special_default\":" << (eg::guard::kAllowSpecialDefault ? "true" : "false")
            << ",\"neg_zero_canonicalized\":true,"
            << "\"max_embed_body_bytes\":" << eg::guard::kMaxEmbedBody
            << ",\"max_ingest_body_bytes\":" << eg::guard::kMaxIngestBody
            << ",\"socket_timeout_sec\":" << eg::guard::kSocketTimeoutSec
            << ",\"drain_timeout_sec\":" << eg::guard::kDrainTimeoutSec
            << ",\"loopback_only\":true,\"requests_served\":" << st->req_count.load()
            << ",\"memory\":" << eg::memory_accounting_json(mem) << "}";
        send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
    } else if (method == "POST" && path == "/v1/shutdown") {
        send_http_json(cfd, 200, "OK", "{\"status\":\"shutting_down\"}", st->ca_statutory_headers);
        g_stop = 1;
        if (g_sigpipe_w >= 0) {
            const char c = 1;
            const ssize_t n = ::write(static_cast<int>(g_sigpipe_w), &c, 1);
            (void)n;
        }
    } else if (method == "POST" && path == "/v1/ingest") {
        std::ostringstream oss;
        oss << "{\"status\":\"ingest_accepted\",\"bytes\":" << body.size()
            << ",\"chunked\":" << (req.chunked ? "true" : "false")
            << ",\"limit_bytes\":" << eg::guard::kMaxIngestBody << "}";
        send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
    } else if (method == "POST" && path == "/v1/kolmogorov_audit") {
        std::vector<double> a, b;
        if (!extract_json_double_array(body, "a", a) || !extract_json_double_array(body, "b", b)) {
            send_http_json(cfd, 400, "Bad Request", "{\"error\":\"expected_numeric_arrays_a_and_b\"}",
                           st->ca_statutory_headers);
        } else {
            auto r = eg::two_sample_kolmogorov_w1(a, b);
            std::ostringstream oss;
            oss << std::setprecision(10)
                << "{\"n_a\":" << a.size() << ",\"n_b\":" << b.size()
                << ",\"d_ks\":" << r.d_ks << ",\"ks_p_asymp\":" << r.ks_p_asymp
                << ",\"w1_distance\":" << r.w1_distance << ",\"mean_diff\":" << r.mean_diff
                << ",\"cvar96_a\":" << r.cvar96_a << ",\"cvar96_b\":" << r.cvar96_b
                << ",\"kurt_a\":" << r.kurt_a << ",\"kurt_b\":" << r.kurt_b << "}";
            send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
        }
    } else if (method == "POST" && path == "/v1/embeddings") {
        try {
            const EmbedClassification c = classify_embed_body(body);
            if (!c.check.ok) {
                send_embed_validation_error(cfd, st->ca_statutory_headers, c.check.error);
                ::close(cfd);
                return;
            }
            const int seq_cap = std::max(1, c.max_seq_len);
            std::vector<eg::EmbeddingOutput> outs;
            if (c.has_sc) {
                std::string sc_text = st->sc.serialize_raw(c.sc_counts, 2048);
                outs.push_back(st->encode_text(sc_text, std::min(seq_cap, 6400)));
            } else if (c.has_imgs) {
                std::string text;
                (void)extract_json_string(body, "input", text);
                std::vector<eg::PreparedVisionInput> imgs;
                for (const auto& ip : c.img_paths) {
                    imgs.push_back(eg::prepare_gemma4v_image(eg::load_image_file(ip), c.max_soft_tokens));
                }
                outs.push_back(st->encode_multimodal(text, imgs, seq_cap));
            } else if (c.has_arr) {
                for (const auto& s : c.inputs) outs.push_back(st->encode_text(s, seq_cap));
            } else {
                outs.push_back(st->encode_text(c.single, seq_cap));
            }

            std::ostringstream oss;
            oss << std::setprecision(7);
            oss << "{\"object\":\"list\",\"model\":\"google/embeddinggemma-biomed\",\"dimensions\":" << c.dim
                << ",\"data\":[";
            for (size_t i = 0; i < outs.size(); ++i) {
                if (i > 0) oss << ",";
                const auto& o = outs[i];
                const auto& sel = (c.dim == 256) ? o.emb256 : ((c.dim == 512) ? o.emb512 : o.emb768);
                oss << "{\"object\":\"embedding\",\"index\":" << i
                    << ",\"seq_len\":" << o.seq_len
                    << ",\"vision_soft_tokens\":" << o.vision_soft_tokens
                    << ",\"nan_inf\":" << o.nan_inf_count
                    << ",\"embedding\":";
                append_vec_json(oss, sel);
                oss << "}";
            }
            oss << "]}";
            send_http_json(cfd, 200, "OK", oss.str(), st->ca_statutory_headers);
        } catch (const eg::BackendNotImplemented& ex) {
            send_http_json(cfd, 501, "Not Implemented",
                           std::string("{\"error\":\"not_implemented\",\"detail\":\"") +
                               json_escape(ex.what()) + "\"}",
                           st->ca_statutory_headers);
        } catch (const std::exception& ex) {
            send_http_json(cfd, 500, "Internal Server Error",
                           std::string("{\"error\":\"") + json_escape(ex.what()) + "\"}",
                           st->ca_statutory_headers);
        }
    } else {
        send_http_json(cfd, 404, "Not Found", "{\"error\":\"not_found\"}", st->ca_statutory_headers);
    }
    ::close(cfd);
}

// ---------------------------------------------------------------------------
// CPU guard self-test (no GPU, no sockets bound)
// ---------------------------------------------------------------------------
int run_self_test_guards() {
    using namespace eg::guard;
    int pass = 0;
    int total = 0;
    bool ok = true;
    auto check = [&](bool cond, const char* name) {
        ++total;
        if (cond) {
            ++pass;
        } else {
            ok = false;
            std::fprintf(stderr, "[FE-GUARD FAIL] %s\n", name);
        }
    };

    // Constants.
    check(kMaxEmbedBody == 8u * 1024u * 1024u, "embed body limit 8 MiB");
    check(kMaxIngestBody == 512u * 1024u * 1024u, "ingest body limit 512 MiB");
    check(kSocketTimeoutSec == 300, "socket timeout 300 s");
    check(kDrainTimeoutSec == 15, "drain timeout 15 s");
    check(kMaxSeqLen == 8192, "max seq len 8192");
    check(kAllowSpecialDefault == false, "allow_special default false");
    check(!is_trained_mrl_dim(128), "dim 128 untrained");
    check(is_trained_mrl_dim(768) && is_trained_mrl_dim(512) && is_trained_mrl_dim(256), "trained MRL shells");

    // Strict Content-Length parsing.
    size_t v = 0;
    check(parse_content_length("0", kMaxEmbedBody, v) == ParseStatus::Ok && v == 0, "CL 0");
    check(parse_content_length(" 8388608 ", kMaxEmbedBody, v) == ParseStatus::Ok && v == 8388608, "CL 8 MiB");
    check(parse_content_length("8388609", kMaxEmbedBody, v) == ParseStatus::TooLarge, "CL 8 MiB + 1 -> 413");
    check(parse_content_length("-1", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL negative -> 400");
    check(parse_content_length("+5", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL plus -> 400");
    check(parse_content_length("12abc", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL junk -> 400");
    check(parse_content_length("", kMaxEmbedBody, v) == ParseStatus::Invalid, "CL empty -> 400");
    check(parse_content_length("999999999999999999999999999999", kMaxEmbedBody, v) == ParseStatus::Invalid,
          "CL 64-bit overflow -> 400");
    check(parse_content_length("536870912", kMaxIngestBody, v) == ParseStatus::Ok && v == 536870912ULL,
          "CL 512 MiB ingest");
    check(parse_content_length("536870913", kMaxIngestBody, v) == ParseStatus::TooLarge,
          "CL 512 MiB + 1 ingest -> 413");

    // Chunked decoder: valid, cumulative overflow, malformed.
    {
        ChunkedDecoder dec(1024);
        std::string out;
        const std::string wire = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        ParseStatus s = ParseStatus::Incomplete;
        for (char ch : wire) s = dec.feed(&ch, 1, out);
        check(s == ParseStatus::Ok && out == "hello world" && dec.complete(), "chunked body decoded");
    }
    {
        ChunkedDecoder dec(16);
        std::string out;
        const std::string wire = "8\r\n12345678\r\n9\r\n123456789\r\n0\r\n\r\n";
        check(dec.feed(wire.data(), wire.size(), out) == ParseStatus::TooLarge,
              "chunked cumulative overflow -> 413");
    }
    {
        ChunkedDecoder dec(1024);
        std::string out;
        const std::string wire = "zz\r\nhello\r\n0\r\n\r\n";
        check(dec.feed(wire.data(), wire.size(), out) == ParseStatus::Invalid, "malformed chunked -> 400");
    }

    // Pre-response validation.
    check(check_embed_request(768, 8192, true, false).ok, "valid embed request");
    check(check_embed_request(128, 512, true, false).error == "untrained_matryoshka_dim", "dim 128 rejected");
    check(check_embed_request(512, 8193, true, false).error == "seq_len_exceeds_8192", "seq 8193 rejected");
    check(check_embed_request(768, 0, true, false).error == "seq_len_exceeds_8192", "seq 0 rejected");
    check(check_embed_request(768, 512, false, false).error == "empty_input", "missing input rejected");
    check(check_embed_request(768, 512, true, true).error == "empty_input", "empty input rejected");
    check(classify_embed_body("{\"input\":\"\",\"dimensions\":768}").check.error == "empty_input",
          "classification empty string");
    check(classify_embed_body("{\"input\":[\"a\",\"\"]}").check.error == "empty_input",
          "classification empty batch member");
    check(classify_embed_body("{\"input\":\"x\",\"dimensions\":128}").check.error == "untrained_matryoshka_dim",
          "classification dim 128");
    check(classify_embed_body("{\"input\":\"x\",\"seq_len\":8193}").check.error == "seq_len_exceeds_8192",
          "classification seq 8193");
    check(classify_embed_body("{\"input\":\"x\",\"dimensions\":256}").check.ok, "classification 256 ok");
    check(classify_embed_body("{\"single_cell_counts\":{}}").check.error == "empty_input",
          "classification empty single-cell counts");
    check(classify_embed_body("{\"single_cell_counts\":{\"CD74\":120}}").check.ok,
          "classification single-cell ok");

    // -0.0 canonicalization and MRL slice/norm.
    {
        const float nz = canonicalize_f32(-0.0f);
        check(nz == 0.0f && !std::signbit(nz), "-0.0f canonicalized to +0.0f");
        check(is_negative_zero(-0.0f) && !is_negative_zero(nz), "negative-zero predicate");
        std::vector<float> probe(768);
        for (int i = 0; i < 768; ++i) probe[static_cast<size_t>(i)] = std::sin(float(i + 1) * 0.17f);
        probe[0] = -0.0f;
        probe[1] = -0.0f;
        canonicalize_neg_zero_vec(probe);
        check(!std::signbit(probe[0]) && !std::signbit(probe[1]), "vector -0.0 canonicalized");
        auto z = eg::matryoshka_slice_and_norm(probe.data(), 768);
        const double nrm = eg::kahan_norm_fp64(z.data(), 768);
        check(std::fabs(nrm - 1.0) < 1e-6, "L2 norm after canonicalization");
        const std::vector<double> a = {-0.0, 0.0, 1.0, 2.0};
        const std::vector<double> b = {0.0, 0.0, 1.0, 2.0};
        const auto ka = eg::two_sample_kolmogorov_w1(a, b);
        check(ka.d_ks == 0.0 && ka.w1_distance == 0.0, "audit invariant under -0.0 -> +0.0");
    }

    // Connection registry + self-pipe.
    {
        ConnectionRegistry reg;
        check(reg.active() == 0, "registry starts empty");
        reg.enter();
        check(reg.active() == 1, "registry enter");
        check(!reg.wait_for_zero(0), "registry wait_for_zero(0) false while active");
        reg.leave();
        check(reg.wait_for_zero(1), "registry drains to zero");
        SelfPipe sp;
        check(sp.ok(), "self-pipe created");
        sp.notify();
        char buf[8];
        check(::read(sp.read_fd(), buf, sizeof(buf)) == 1, "self-pipe wakeup byte");
        sp.drain();
    }

    // Socketpair tests of the real HTTP request reader (no port bound, no GPU).
    auto pair_exchange = [](const std::string& wire, ParsedRequest& req, int& code, std::string& body,
                            bool shutdown_write) {
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return false;
        size_t sent = 0;
        while (sent < wire.size()) {
            const ssize_t n = ::send(fds[0], wire.data() + sent, wire.size() - sent, 0);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
        if (shutdown_write) ::shutdown(fds[0], SHUT_WR);
        const bool ok_read = read_request(fds[1], req, code, body);
        ::close(fds[0]);
        ::close(fds[1]);
        return ok_read;
    };
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        check(pair_exchange("GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", req, code, ebody, true) &&
                  req.method == "GET" && req.path == "/healthz" && req.body.empty(),
              "socketpair GET /healthz");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const bool ok_read = pair_exchange(
            "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 8388609\r\n\r\n", req, code, ebody, true);
        check(!ok_read && code == 413 && ebody.find("body_exceeds_limit") != std::string::npos,
              "socketpair CL 8 MiB + 1 -> 413 JSON");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const bool ok_read = pair_exchange(
            "POST /v1/embeddings HTTP/1.1\r\nContent-Length: -1\r\n\r\n", req, code, ebody, true);
        check(!ok_read && code == 400 && ebody.find("invalid_content_length") != std::string::npos,
              "socketpair CL -1 -> 400 JSON");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const bool ok_read = pair_exchange(
            "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 999999999999999999999999999999\r\n\r\n",
            req, code, ebody, true);
        check(!ok_read && code == 400 && ebody.find("invalid_content_length") != std::string::npos,
              "socketpair CL overflow -> 400 JSON");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const bool ok_read = pair_exchange(
            "POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n800001\r\n",
            req, code, ebody, true);
        check(!ok_read && code == 413 && ebody.find("chunked_body_exceeds_limit") != std::string::npos,
              "socketpair chunked cumulative overflow -> 413 JSON");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const bool ok_read = pair_exchange(
            "POST /v1/embeddings HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n",
            req, code, ebody, true);
        check(!ok_read && code == 400 && ebody.find("conflicting") != std::string::npos,
              "socketpair CL + TE conflict -> 400 JSON");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        const std::string wire = "POST /v1/embeddings HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n" +
                                 std::string("5\r\nhello\r\n0\r\n\r\n");
        const bool ok_read = pair_exchange(wire, req, code, ebody, true);
        check(ok_read && req.chunked && req.body == "hello", "socketpair chunked body decoded");
    }
    {
        ParsedRequest req;
        int code = 0;
        std::string ebody;
        std::string big = "GET /healthz HTTP/1.1\r\nX-Pad: ";
        big.append(70000, 'a');
        const bool ok_read = pair_exchange(big, req, code, ebody, true);
        check(!ok_read && code == 431 && ebody.find("headers_exceed") != std::string::npos,
              "socketpair oversized headers -> 431 JSON");
    }
    {
        // Pre-response structured HTTP 400 JSON writer.
        int fds[2] = {-1, -1};
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0) {
            send_embed_validation_error(fds[0], false, "untrained_matryoshka_dim");
            ::shutdown(fds[0], SHUT_WR);
            char buf[512];
            const ssize_t n = ::recv(fds[1], buf, sizeof(buf) - 1, 0);
            std::string resp;
            if (n > 0) resp.assign(buf, static_cast<size_t>(n));
            check(resp.find("HTTP/1.1 400 Bad Request") != std::string::npos &&
                      resp.find("\"error\":\"untrained_matryoshka_dim\"") != std::string::npos,
                  "pre-response HTTP 400 JSON");
            ::close(fds[0]);
            ::close(fds[1]);
        } else {
            check(false, "socketpair for 400 writer");
        }
    }

    // Host build must not fake silicon.
    {
        auto be = eg::make_cuda_backend();
        check(be != nullptr, "backend factory returns an object");
        if (!EG_FE_CUDA_BUILD) {
            check(!be->available(), "host stub backend reports unavailable");
            bool threw = false;
            try {
                be->load(0, "checkpoints/active", "");
            } catch (const std::exception&) {
                threw = true;
            }
            check(threw, "host stub backend refuses load");
        }
    }

    // Serializer golden fixture is part of the frontend startup contract.
    std::string golden_actual;
    check(eg::ScCanonicalSerializer::verify_golden_fixture(&golden_actual), "serializer golden fixture");

    std::printf("[EG-FE-SELF-TEST] %s %d/%d tests (cpu-only, no GPU, no socket bound)\n",
                ok ? "PASS" : "FAIL", pass, total);
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    std::string host = "127.0.0.1";
    int port = 8058;
    std::string backend = "cuda_auto";
    int device_id = 0;
    bool ca_statutory_headers = false; // strictly opt-in false by default
    bool self_test_guards = false;
    int spot_watchdog_min = eg::SpotWatchdog::kDefaultSpotMinutes;
    std::string weight_root = "checkpoints/active";
    std::string safetensors_path;
    std::string canon_tsv = "fixtures/canonical_genes.tsv";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
        else if (a == "--device" && i + 1 < argc) device_id = std::atoi(argv[++i]);
        else if (a == "--weight-root" && i + 1 < argc) weight_root = argv[++i];
        else if (a == "--safetensors" && i + 1 < argc) safetensors_path = argv[++i];
        else if (a == "--canonical-genes" && i + 1 < argc) canon_tsv = argv[++i];
        else if (a == "--ca-statutory-headers") ca_statutory_headers = true;
        else if (a == "--self-test-guards") self_test_guards = true;
        else if (a == "--spot-watchdog-min" && i + 1 < argc) spot_watchdog_min = std::atoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            std::printf("usage: %s [--host 127.0.0.1] [--port 8058] [--backend cuda_auto|cuda_blackwell|cuda_spark]\n"
                        "          [--device N] [--weight-root DIR] [--safetensors FILE] [--canonical-genes FILE]\n"
                        "          [--ca-statutory-headers] [--spot-watchdog-min 180] [--self-test-guards]\n",
                        argv[0]);
            return 0;
        } else {
            std::cerr << "unknown argument: " << a << "\n";
            return 2;
        }
    }

    if (self_test_guards) {
        return run_self_test_guards();
    }

    // Host-build argument values are intentionally parsed but unused until a CUDA backend exists.
    (void)port;
    (void)device_id;
    (void)ca_statutory_headers;
    (void)spot_watchdog_min;
    (void)weight_root;
    (void)safetensors_path;
    (void)canon_tsv;

    if (!eg::guard::is_loopback_host(host)) {
        std::cerr << "REFUSED: eg_cuda_spark_fe binds strictly to 127.0.0.1 loopback only.\n";
        return 2;
    }
    if (backend != "cuda_auto" && backend != "cuda_blackwell" && backend != "cuda_spark") {
        std::cerr << "REFUSED: CPU neural fallback is banned; use --backend cuda_auto, cuda_blackwell, or cuda_spark.\n";
        return 2;
    }

#if !EG_FE_CUDA_BUILD
    std::cerr << "REFUSED: host build has no CUDA backend (EG_ENABLE_CUDA=0); rebuild with nvcc for "
                 "-arch=sm_120 (RTX PRO 6000) or -arch=sm_121a (DGX Spark GB10). Only --self-test-guards "
                 "runs without an accelerator.\n";
    return 2;
#else
    eg::guard::SelfPipe sigpipe;
    if (!sigpipe.ok()) {
        std::perror("pipe2");
        return 1;
    }
    g_sigpipe_w = sigpipe.write_fd();
    ::signal(SIGTERM, handle_sig);
    ::signal(SIGINT, handle_sig);
    ::signal(SIGPIPE, SIG_IGN);

    auto st = std::make_shared<ServiceState>();
    st->backend_name = backend;
    st->device_id = device_id;
    st->ca_statutory_headers = ca_statutory_headers;
    st->sc.load_canonical_genes(canon_tsv);
    if (st->sc.num_canonical_genes() != eg::GeometryExpectation::kCanonicalGenes) {
        std::cerr << "FATAL: canonical gene table does not contain 18,080 symbols.\n";
        return 2;
    }
    if (!eg::ScCanonicalSerializer::verify_golden_fixture()) {
        std::cerr << "FATAL: golden single-cell fixture failed.\n";
        return 2;
    }
    st->backend = eg::make_cuda_backend();
    try {
        st->backend->load(device_id, weight_root, safetensors_path);
    } catch (const std::exception& ex) {
        std::cerr << "FATAL: CUDA backend load failed: " << ex.what() << "\n";
        return 2;
    }
    if (!st->backend->available()) {
        std::cerr << "FATAL: CUDA backend is not available.\n";
        return 2;
    }

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { std::perror("socket"); return 1; }
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    const int fl = ::fcntl(sfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(sfd, F_SETFL, fl | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        ::close(sfd);
        return 1;
    }
    if (::listen(sfd, 64) != 0) {
        std::perror("listen");
        ::close(sfd);
        return 1;
    }

    eg::SpotWatchdog watchdog(static_cast<uint64_t>(spot_watchdog_min > 0 ? spot_watchdog_min : 0) * 60u);
    if (spot_watchdog_min > 0) watchdog.arm();

    std::printf("[EG-FE] Listening strictly on 127.0.0.1:%d (backend=%s, dev=%d, canonical_genes=%zu, "
                "audio_stripped=1, fp16_banned=1, ca_headers=%d, max_embed=%zu, max_ingest=%zu, "
                "timeout=%ds, allow_special=0, spot_watchdog_min=%d)\n",
                port, st->backend->backend_name(), device_id, st->sc.num_canonical_genes(),
                st->ca_statutory_headers ? 1 : 0, eg::guard::kMaxEmbedBody, eg::guard::kMaxIngestBody,
                eg::guard::kSocketTimeoutSec, spot_watchdog_min);
    std::fflush(stdout);

    while (!g_stop) {
        pollfd pfds[2];
        pfds[0] = {sfd, POLLIN, 0};
        pfds[1] = {sigpipe.read_fd(), POLLIN, 0};
        const int pr = ::poll(pfds, 2, 250);
        if (pr <= 0) continue;
        if (pfds[1].revents & POLLIN) {
            sigpipe.drain();
        }
        if (g_stop) break;
        if (pfds[0].revents & POLLIN) {
            const int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
                continue;
            }
            st->registry.enter();
            std::thread([cfd, st]() {
                handle_client(cfd, st.get());
                st->registry.leave();
            }).detach();
        }
    }

    watchdog.disarm();
    ::close(sfd);
    const bool drained = st->registry.wait_for_zero(eg::guard::kDrainTimeoutSec);
    std::printf("[EG-FE] Clean shutdown complete (drained=%d, active_connections=%zu, timeout=%ds, SIGKILL=0).\n",
                drained ? 1 : 0, st->registry.active(), eg::guard::kDrainTimeoutSec);
    std::fflush(stdout);
    return drained ? 0 : 1;
#endif
}
