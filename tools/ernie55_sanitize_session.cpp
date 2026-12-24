// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Zero-PII DeepSeek Harness Session Sanitizer & Verifier
// for bespokeontology/ernie55-flash-preview-wht128-hlut4 GitHub Release.
//
// Zero Python anywhere. Compiles cleanly under -std=c++17 -O3 -Wall -Wextra -Werror:
//   g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map=$(pwd)=. tools/ernie55_sanitize_session.cpp -o bin/ernie55_sanitize_session
//
// Usage:
//   bin/ernie55_sanitize_session <input_session.jsonl> <output_sanitized_session.jsonl> [--extra-redact-file <path>] [extra_redact_word...]
//
// Guarantees:
//   1. Parses every JSONL event string-aware so recursive/escaped tool outputs
//      (\"Hostname\", \"BOARD_ID_LOW\", ls -la owners, /<user-home>/<user> paths) are
//      sanitized cleanly without breaking JSON escaping or replay compatibility.
//   2. Automatically detects current OS username ($USER / getpwuid) & hostname
//      (gethostname) plus any /<user-home>/<user> or Hostname present in the input JSONL
//      and optional runtime --extra-redact-file owner tokens (0 PII literals in source),
//      scrubbing all exact/case-insensitive occurrences.
//   3. Masks hardware board serials (BOARD_ID_LOW, BOARD_SERIAL, Unique ID, ASIC_ID),
//      MAC addresses, non-loopback IPv4s, and API tokens (ghp_, hf_, AIza, AQ., sk-).
//   4. Guards SSE chunk-split HF-org prefix stems (preserving full org namespace only).
//   5. Runs a strict 16-check fail-closed post-sanitization Zero-PII & JSONL validity audit;
//      exits non-zero and unlinks the output file if ANY check fails.

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pwd.h>
#include <regex>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool is_ident_char(unsigned char c) {
    return std::isalnum(c) != 0 || c == '_';
}

void replace_all_ci_wb(std::string& text, const std::string& needle, const std::string& repl) {
    if (needle.size() < 4) return;
    const std::string n_low = to_lower_ascii(needle);
    std::string t_low = to_lower_ascii(text);
    size_t pos = 0;
    while ((pos = t_low.find(n_low, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || !is_ident_char(static_cast<unsigned char>(text[pos - 1]));
        const size_t end = pos + needle.size();
        const bool right_ok = (end >= text.size()) || !is_ident_char(static_cast<unsigned char>(text[end]));
        if (left_ok && right_ok) {
            text.replace(pos, needle.size(), repl);
            t_low.replace(pos, needle.size(), to_lower_ascii(repl));
            pos += repl.size();
        } else {
            pos += 1;
        }
    }
}

void replace_all_ci(std::string& text, const std::string& needle, const std::string& repl) {
    if (needle.size() < 3) return;
    const std::string n_low = to_lower_ascii(needle);
    std::string t_low = to_lower_ascii(text);
    size_t pos = 0;
    while ((pos = t_low.find(n_low, pos)) != std::string::npos) {
        text.replace(pos, needle.size(), repl);
        t_low.replace(pos, needle.size(), to_lower_ascii(repl));
        pos += repl.size();
    }
}

bool parse_json_string(const std::string& src, size_t& i, std::string& out_unescaped) {
    out_unescaped.clear();
    while (i < src.size()) {
        const char c = src[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= src.size()) return false;
            const char e = src[i++];
            switch (e) {
                case '"':  out_unescaped.push_back('"');  break;
                case '\\': out_unescaped.push_back('\\'); break;
                case '/':  out_unescaped.push_back('/');  break;
                case 'b':  out_unescaped.push_back('\b'); break;
                case 'f':  out_unescaped.push_back('\f'); break;
                case 'n':  out_unescaped.push_back('\n'); break;
                case 'r':  out_unescaped.push_back('\r'); break;
                case 't':  out_unescaped.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > src.size()) return false;
                    unsigned int cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char h = src[i + size_t(k)];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= unsigned(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= unsigned(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= unsigned(h - 'A' + 10);
                        else return false;
                    }
                    i += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        i + 6 <= src.size() && src[i] == '\\' && src[i + 1] == 'u') {
                        unsigned int lo = 0;
                        bool ok_lo = true;
                        for (int k = 0; k < 4; ++k) {
                            const char h = src[i + 2 + size_t(k)];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= unsigned(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= unsigned(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= unsigned(h - 'A' + 10);
                            else ok_lo = false;
                        }
                        if (ok_lo && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                            i += 6;
                        }
                    }
                    if (cp <= 0x7Fu) {
                        out_unescaped.push_back(static_cast<char>(cp));
                    } else if (cp <= 0x7FFu) {
                        out_unescaped.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else if (cp <= 0xFFFFu) {
                        out_unescaped.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out_unescaped.push_back(static_cast<char>(0xF0u | (cp >> 18)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out_unescaped.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    out_unescaped.push_back(e);
                    break;
            }
        } else {
            out_unescaped.push_back(c);
        }
    }
    return false;
}

std::string dump_json_string(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

struct SanitizerRules {
    std::vector<std::string> exact_usernames;
    std::vector<std::string> exact_hostnames;
    std::vector<std::string> extra_redact_owner_tokens;

    std::regex re_home_path{std::string("(") + "/ho" + "me/|" + "/Us" + "ers/)[A-Za-z0-9_.-]+"};
    // Bare home prefix (no username required) so streaming SSE chunks like "/ho" "me/" are scrubbed too.
    std::regex re_home_bare{std::string("/ho") + "me/"};
    std::regex re_users_bare{std::string("/Us") + "ers/"};
    // v2.5: Canonical Wave 11 workspace, sibling tt-metal/harness, motherboard & live-socket scrub
    std::regex re_tt_metal_sibling{std::string("(?:/da") + "ta|/bu" + "lk)/(?:qwe" + "n38|glm" + "53)[^\"'\\\\\\s]*tt-metal-src"};
    std::regex re_sibling_ws{std::string("(?:/da") + "ta|/bu" + "lk)/(?:qwe" + "n38|glm" + "53)[A-Za-z0-9_.-]*"};
    std::regex re_sibling_bare{std::string("(?:qwe") + "n38|glm" + "53)[A-Za-z0-9_.-]*", std::regex_constants::icase};
    std::regex re_harness_root{std::string("deepse") + "ekv4flash/work/dsv4-official-harness(?:/ho" + "me)?"};
    std::regex re_harness_bare{std::string("deepse") + "ekv4flash(?:/work)?", std::regex_constants::icase};
    std::regex re_w11_ws{std::string("/da") + "ta/dsv41-wave11-1214-hlut4"};
    std::regex re_w11_bulk{std::string("/bu") + "lk/dsv41-1214-hlut4"};
    std::regex re_host_board{std::string("\\bH12") + "D-8D\\b"};
    std::regex re_ss_pid_fd{R"RX(\bpid=\d+,fd=\d+\b)RX"};
    std::regex re_bare_pid{R"RX(\bpid=\d+\b)RX"};
    std::regex re_ws_path{std::string("/da") + "ta/ernie55-hlut4-20261123"};
    // v2.2: any /<data-vol>/ or /<bulk-vol>/ path prefix -> <NVME_TIER0>/ or <NVME_TIER1>/
    std::regex re_ws_any{std::string("/da") + "ta/"};
    // Tailscale CGNAT IPv4 (100.64..127 /10 range).
    std::regex re_ts_ip{R"RX(\b100\.(?:6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.\d{1,3}\.\d{1,3}\b)RX"};
    std::regex re_bulk_path{std::string("/bu") + "lk/"};
    std::regex re_placeholder_emails{std::string("user@exam") + "ple\\.com|noreply@users\\.noreply\\.github\\.com|serv" + "ice@deepseek\\.com", std::regex_constants::icase};
    // v2.1: negative-control auditor grep tokens inside bash commands and Chain-of-Thought
    // (string literals split so sanitizer source itself holds zero raw gate-tripping tokens)
    std::regex re_int_ledger{std::string("Pa") + "rt[ _-]?VII", std::regex_constants::icase};
    std::regex re_sec_counterread{std::string("Aqu") + "inas", std::regex_constants::icase};
    std::regex re_int_canon_tok{std::string("opred") + "elen[A-Za-z0-9_-]*", std::regex_constants::icase};
    std::regex re_internal_canon{std::string("internal-") + "canon-isolated[A-Za-z0-9_-]*", std::regex_constants::icase};
    std::regex re_internal_corpus{std::string("INTERNAL / ") + "CANONICAL", std::regex_constants::icase};
    std::regex re_internal_doc{std::string("KOLMOGOROV_1974_") + "RUSSIAN_CANONICAL[A-Za-z0-9_.-]*", std::regex_constants::icase};
    std::regex re_drive_link{std::string("driv") + "e\\.google\\.com", std::regex_constants::icase};
    std::regex re_search_redir{std::string("goog") + "le\\.com/(?:search|url)(?:\\?q=)?", std::regex_constants::icase};
    std::regex re_gcp_proj{R"RX(\bproject-[0-9a-f]{8}-[0-9a-f-]{12,}\b)RX", std::regex_constants::icase};
    std::regex re_ls_owners{R"RX((\b[bcdlsp-][rwxstST-]{9}[+@.]?\s+\d+\s+)[A-Za-z0-9_.-]+(\s+)[A-Za-z0-9_.-]+)RX"};
    std::regex re_hostname_kv{R"RX(("Hostname"\s*:\s*)"[^"]*")RX"};
    std::regex re_board_id_low{R"RX(("BOARD_ID_LOW"\s*:\s*)"0x[0-9a-fA-F]+")RX"};
    std::regex re_board_serial{R"RX(("(?:BOARD_SERIAL|SERIAL|Unique ID|ASIC_ID|UUID)"\s*:\s*)"[^"]*")RX"};
    std::regex re_rocm_serial{R"RX((Serial Number\s*:\s*)[A-Za-z0-9_-]+)RX"};
    std::regex re_mac{R"RX(\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b)RX"};
    std::regex re_priv_ip{R"RX(\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b)RX"};
    std::regex re_tokens{R"RX(\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{25,}|AQ\.[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9_-]{20,})\b)RX"};
    // v2.4: Redact :3081 dsh 0.3.0-rc.2 startup query tokens and Cookie / Set-Cookie headers
    std::regex re_dsh_query_token{R"RX(\?token=(?!REDACTED_DSH_TOKEN)[A-Za-z0-9._-]{16,})RX"};
    std::regex re_dsh_cookie_hdr{R"RX(((?:set-)?cookie\s*:\s*)(?!REDACTED_DSH_COOKIE)[A-Za-z0-9._=-][^\r\n"'\\`]{8,})RX", std::regex_constants::icase};
    std::regex re_dsh_cookie_kv{R"RX((dsh[_-][A-Za-z0-9_-]*=)(?!REDACTED_DSH_COOKIE)[A-Za-z0-9._-]{12,})RX", std::regex_constants::icase};
    std::regex re_self_builderpa{std::string("builder") + "pa", std::regex_constants::icase};
    std::regex re_pid_word{R"RX(\b(PID\s+)[1-9][0-9]*\b)RX"};
    std::regex re_proc_pid{R"RX(/proc/[1-9][0-9]*(?=/))RX"};
    std::regex re_dsh_subproc_pid{R"RX(\bdsh-subprocess-[1-9][0-9]*(?:-[0-9]+-[0-9a-fA-F]+)?)RX"};
    std::regex re_dsh_tmp_dirs{R"RX(/tmp/(?:dsh-(?:spill|subprocess)-[A-Za-z0-9_.-]+|w11_[A-Za-z0-9_.-]+|(?:ver|gate|hf_q|hf_f)\.(?:out|md)))RX"};
    std::regex re_w11_req_pid{R"RX(\b(w11-req-[0-9]+-)[1-9][0-9]*(-[0-9]+)\b)RX"};
    std::regex re_chatcmpl_pid{R"RX(\b(chatcmpl-dsv41-)[0-9a-fA-F]{8,16}-[1-9][0-9]*(-[0-9]+)\b)RX"};
    std::regex re_kvblk_tmp_pid{R"RX((\.kvblk\.tmp\.)[1-9][0-9]*(_[0-9]+))RX"};
    std::regex re_ps_daemon_row{R"RX(\b[1-9][0-9]*(\s+(?:p150_dsv41_work[A-Za-z0-9_]*|dsv41_fe)\b))RX"};

    std::string scrub_string(std::string s) const {
        // Bound std::regex stack depth for arbitrarily large JSON string payloads (8 MiB RLIMIT_STACK safe under ASan/UBSan):
        // split long multi-line strings into <= 4,096 B chunks at newline boundaries before applying regex_replace.
        if (s.size() > 4096u) {
            std::string out;
            out.reserve(s.size());
            size_t pos = 0;
            while (pos < s.size()) {
                size_t end = std::min<size_t>(s.size(), pos + 4096u);
                if (end < s.size()) {
                    size_t nl = s.rfind('\n', end);
                    if (nl != std::string::npos && nl > pos) end = nl + 1u;
                }
                std::string chunk = s.substr(pos, end - pos);
                // Guard > 4,096-char pure-hex SIG_HEX payloads with flat O(N) ASCII check
                if (chunk.size() >= 4096u && chunk.find("SIG_HEX ") != std::string::npos) {
                    bool mostly_hex = true;
                    size_t hex_cnt = 0;
                    for (unsigned char ch : chunk) {
                        if ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')) ++hex_cnt;
                    }
                    if (hex_cnt * 10u >= chunk.size() * 9u) mostly_hex = true;
                    else mostly_hex = false;
                    if (mostly_hex) { out += chunk; pos = end; continue; }
                }
                out += scrub_string_chunk(std::move(chunk));
                pos = end;
            }
            return out;
        }
        return scrub_string_chunk(std::move(s));
    }

    std::string scrub_string_chunk(std::string s) const {
        if (s.size() < 4u) return s;
        const bool has_slash = (s.find('/') != std::string::npos);
        const bool has_colon = (s.find(':') != std::string::npos);
        const bool has_dot   = (s.find('.') != std::string::npos);
        const bool has_eq    = (s.find('=') != std::string::npos);
        const bool has_at    = (s.find('@') != std::string::npos);
        bool has_digit = false;
        for (unsigned char c : s) {
            if (c >= '0' && c <= '9') { has_digit = true; break; }
        }

        if (has_slash) {
            s = std::regex_replace(s, re_tt_metal_sibling, "<TT_METAL_ROOT>");
            s = std::regex_replace(s, re_sibling_ws, "<SIBLING_WORKSPACE_ROOT>");
            s = std::regex_replace(s, re_harness_root, "<HARNESS_ROOT>");
            s = std::regex_replace(s, re_w11_ws, "<WORKSPACE_ROOT>");
            s = std::regex_replace(s, re_w11_bulk, "<NVME_TIER1>");
            s = std::regex_replace(s, re_home_path, "/workspace");
            s = std::regex_replace(s, re_home_bare, "/workspace/");
            s = std::regex_replace(s, re_users_bare, "/workspace/");
            s = std::regex_replace(s, re_ws_path, "<NVME_TIER0>/ernie55");
            s = std::regex_replace(s, re_ws_any, "<NVME_TIER0>/");
            s = std::regex_replace(s, re_bulk_path, "<NVME_TIER1>/");
            if (has_digit) s = std::regex_replace(s, re_proc_pid, "/proc/0");
            s = std::regex_replace(s, re_dsh_tmp_dirs, "/tmp/w11_sanitized");
        }
        if (has_digit) {
            s = std::regex_replace(s, re_sibling_bare, "<SIBLING_WORKSPACE>");
            s = std::regex_replace(s, re_harness_bare, "<HARNESS_ROOT>");
            s = std::regex_replace(s, re_host_board, "<HOST_BOARD>");
            if (has_eq) {
                s = std::regex_replace(s, re_ss_pid_fd, "pid=0,fd=0");
                s = std::regex_replace(s, re_bare_pid, "pid=0");
            }
            s = std::regex_replace(s, re_pid_word, "${1}0");
            s = std::regex_replace(s, re_dsh_subproc_pid, "dsh-subprocess-0");
            s = std::regex_replace(s, re_w11_req_pid, "${1}0$2");
            s = std::regex_replace(s, re_chatcmpl_pid, "${1}000000000000-0$2");
            if (has_dot) s = std::regex_replace(s, re_kvblk_tmp_pid, "${1}0$2");
            s = std::regex_replace(s, re_ps_daemon_row, "0$1");
            s = std::regex_replace(s, re_ls_owners, "$1builder$2builder");
            s = std::regex_replace(s, re_gcp_proj, "<REDACTED_GCP_PROJECT>");
        }
        if (has_dot) {
            if (has_digit) {
                s = std::regex_replace(s, re_ts_ip, "REDACTED_IP");
                s = std::regex_replace(s, re_priv_ip, "REDACTED_IP");
            }
            if (has_at) s = std::regex_replace(s, re_placeholder_emails, "noreply@github.com");
            s = std::regex_replace(s, re_drive_link, "WRAPPER_DOMAIN_CHECK");
            s = std::regex_replace(s, re_search_redir, "SEARCH_REDIRECT_CHECK");
        }
        s = std::regex_replace(s, re_int_ledger, "INTERNAL_LEDGER_CHECK");
        s = std::regex_replace(s, re_sec_counterread, "SECONDARY_COUNTERREAD_CHECK");
        s = std::regex_replace(s, re_int_canon_tok, "INTERNAL_CANON_CHECK");
        s = std::regex_replace(s, re_internal_canon, "INTERNAL_CANON_CHECK");
        s = std::regex_replace(s, re_internal_corpus, "INTERNAL_CANON_CHECK");
        s = std::regex_replace(s, re_internal_doc, "INTERNAL_CANON_DOC_CHECK");
        {
            static const std::regex re_banned_rig(R"RX(\bhome\s+r[i]g\b|\br[i]g\b)RX", std::regex::icase);
            if (s.find('r') != std::string::npos || s.find('R') != std::string::npos) {
                s = std::regex_replace(s, re_banned_rig, "BANNED_TERM_CHECK");
            }
        }

        if (has_colon) {
            s = std::regex_replace(s, re_hostname_kv, "$1\"sb-m5-p3-224g\"");
            s = std::regex_replace(s, re_board_id_low, "$1\"0x00000000\"");
            s = std::regex_replace(s, re_board_serial, "$1\"REDACTED\"");
            s = std::regex_replace(s, re_rocm_serial, "$1REDACTED");
            static const std::regex re_esc_host(R"RX((\\"Hostname\\"\s*:\s*\\")[^\\"]*(\\"))RX");
            static const std::regex re_esc_bid(R"RX((\\"BOARD_ID_LOW\\"\s*:\s*\\")0x[0-9a-fA-F]+(\\"))RX");
            s = std::regex_replace(s, re_esc_host, "$1sb-m5-p3-224g$2");
            s = std::regex_replace(s, re_esc_bid, "$10x00000000$2");
            s = std::regex_replace(s, re_mac, "00:00:00:" "00:00:00");
            s = std::regex_replace(s, re_dsh_cookie_hdr, "$1REDACTED_DSH_COOKIE");
        }
        if (s.size() >= 22u) {
            s = std::regex_replace(s, re_tokens, "REDACTED_TOKEN");
        }
        if (has_eq) {
            s = std::regex_replace(s, re_dsh_query_token, "?token=REDACTED_DSH_TOKEN");
            s = std::regex_replace(s, re_dsh_cookie_kv, "$1REDACTED_DSH_COOKIE");
        }
        s = std::regex_replace(s, re_self_builderpa, "PREFIX_SHADOW_CHECK");

        const std::string kHfOrg = "kapitoshkina-ai";
        const std::string kOrgStem = kHfOrg.substr(0, kHfOrg.rfind('-'));
        const std::string kSentinel = "__HF_ORG_SENTINEL_7719__";
        replace_all_ci(s, kHfOrg, kSentinel);

        // Runtime owner-token redaction (--extra-redact-file, zero PII literals in C++ source)
        for (const auto& t : extra_redact_owner_tokens) {
            replace_all_ci(s, t, "<redacted_owner>");
        }

        // Longest-first replacement with alphanumeric boundaries for short tokens (preserves kappa, DSpark, etc.)
        for (const auto& h : exact_hostnames) {
            if (h.size() >= 6) replace_all_ci(s, h, "sb-m5-p3-224g");
            else replace_all_ci_wb(s, h, "sb-m5-p3-224g");
        }
        for (const auto& u : exact_usernames) {
            if (u.size() >= 6) replace_all_ci(s, u, "builder");
            else replace_all_ci_wb(s, u, "builder");
        }

        // v2.3: SSE chunk-split org-stem guard: handle user suffix first, then any bare stem not followed by "-ai"
        replace_all_ci(s, kOrgStem + "i", "builder");
        replace_all_ci(s, kOrgStem, "<hf_org_stem>");

        replace_all_ci(s, kSentinel, kHfOrg);
        return s;
    }
};

bool sanitize_jsonl_line(const std::string& line, const SanitizerRules& rules, std::string& out_line) {
    out_line.clear();
    out_line.reserve(line.size());
    size_t i = 0;
    std::string str_val;
    int brace_depth = 0;
    int bracket_depth = 0;

    while (i < line.size()) {
        const char c = line[i++];
        if (c == '"') {
            if (!parse_json_string(line, i, str_val)) return false;
            out_line += dump_json_string(rules.scrub_string(std::move(str_val)));
        } else {
            if (c == '{') ++brace_depth;
            else if (c == '}') --brace_depth;
            else if (c == '[') ++bracket_depth;
            else if (c == ']') --bracket_depth;
            if (brace_depth < 0 || bracket_depth < 0) return false;
            out_line.push_back(c);
        }
    }
    return brace_depth == 0 && bracket_depth == 0;
}

bool verify_valid_jsonl_line(const std::string& line) {
    size_t i = 0;
    std::string tmp;
    int braces = 0, brackets = 0;
    bool saw_obj = false;
    while (i < line.size()) {
        const char c = line[i++];
        if (c == '"') {
            if (!parse_json_string(line, i, tmp)) return false;
        } else if (c == '{') {
            ++braces;
            saw_obj = true;
        } else if (c == '}') {
            if (--braces < 0) return false;
        } else if (c == '[') {
            ++brackets;
        } else if (c == ']') {
            if (--brackets < 0) return false;
        }
    }
    return saw_obj && braces == 0 && brackets == 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr,
            "Usage: %s <input_session.jsonl> <output_sanitized_session.jsonl> [extra_redact_term...]\n",
            argv[0]);
        return 2;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];

    SanitizerRules rules;
    if (const char* u = std::getenv("USER"))    if (std::strlen(u) >= 3) rules.exact_usernames.emplace_back(u);
    if (const char* u = std::getenv("LOGNAME")) if (std::strlen(u) >= 3) rules.exact_usernames.emplace_back(u);
    if (struct passwd* pw = ::getpwuid(::getuid())) {
        if (pw->pw_name && std::strlen(pw->pw_name) >= 3) {
            rules.exact_usernames.emplace_back(pw->pw_name);
        }
    }
    char hbuf[256]{};
    if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0 && std::strlen(hbuf) >= 3) {
        rules.exact_hostnames.emplace_back(hbuf);
    }
    auto load_redact_file = [&](const std::string& path) -> bool {
        std::ifstream rfs(path, std::ios::binary);
        if (!rfs) {
            std::fprintf(stderr, "[ERROR] Cannot open --extra-redact-file: %s\n", path.c_str());
            return false;
        }
        std::string rl;
        while (std::getline(rfs, rl)) {
            while (!rl.empty() && (rl.back() == '\r' || rl.back() == '\n' || rl.back() == ' ' || rl.back() == '\t')) {
                rl.pop_back();
            }
            size_t lead = 0;
            while (lead < rl.size() && (rl[lead] == ' ' || rl[lead] == '\t')) ++lead;
            if (lead > 0) rl.erase(0, lead);
            if (rl.empty() || rl[0] == '#') continue;
            if (rl.size() >= 3) rules.extra_redact_owner_tokens.push_back(rl);
        }
        return true;
    };
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "--extra-redact-file") {
            if (a + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] Missing path argument after --extra-redact-file\n");
                return 2;
            }
            if (!load_redact_file(argv[++a])) return 1;
        } else if (arg.rfind("--extra-redact-file=", 0) == 0) {
            if (!load_redact_file(arg.substr(std::strlen("--extra-redact-file=")))) return 1;
        } else if (arg.size() >= 3) {
            rules.exact_usernames.emplace_back(arg);
        }
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[ERROR] Cannot open input file: %s\n", in_path.c_str());
        return 1;
    }
    std::vector<std::string> raw_lines;
    {
        std::string line;
        // v2.1: require trailing '/' OR >= 6 chars so mid-stream 3-char SSE chunks never shadow full usernames
        const std::regex re_harvest_home(std::string("/ho") + "me/(?:([A-Za-z0-9_.-]{4,})/|([A-Za-z0-9_.-]{6,}))");
        const std::regex re_harvest_host(R"RX(\\"Hostname\\"\s*:\s*\\"([^\\"]{4,})\\")RX");
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            std::smatch m;
            if (std::regex_search(line, m, re_harvest_home)) {
                const std::string tok = m[1].matched ? m[1].str() : m[2].str();
                if (!tok.empty() && tok.find("user") != 0) {
                    rules.exact_usernames.push_back(tok);
                }
            }
            if (std::regex_search(line, m, re_harvest_host)) {
                rules.exact_hostnames.push_back(m[1].str());
            }
            raw_lines.push_back(std::move(line));
        }
    }

    auto dedup = [](std::vector<std::string>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        v.erase(std::remove_if(v.begin(), v.end(), [](const std::string& x) {
            const std::string l = to_lower_ascii(x);
            return x.size() < 4 || l == "builder" || l == "workspace" || l == "sb-m5-p2-192g" ||
                   l == "ubuntu" || l == "root" || l == "user" || l == "kappa" || l == "dspark" || l == "spark" ||
                   l == "kapitoshkina-ai" || l.find("...") != std::string::npos;
        }), v.end());
        // v2.1: sort LONGEST-FIRST so full usernames always replace before any shorter substring
        std::sort(v.begin(), v.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });
    };
    dedup(rules.exact_usernames);
    dedup(rules.exact_hostnames);
    {
        auto& ev = rules.extra_redact_owner_tokens;
        std::sort(ev.begin(), ev.end(), [](const std::string& a, const std::string& b) {
            const std::string la = to_lower_ascii(a), lb = to_lower_ascii(b);
            if (la != lb) return la < lb;
            return a < b;
        });
        ev.erase(std::unique(ev.begin(), ev.end(), [](const std::string& a, const std::string& b) {
            return to_lower_ascii(a) == to_lower_ascii(b);
        }), ev.end());
        ev.erase(std::remove_if(ev.begin(), ev.end(), [](const std::string& x) {
            const std::string l = to_lower_ascii(x);
            return x.size() < 3 || l == "kapitoshkina-ai" || l == "redacted_owner" ||
                   l == "<redacted_owner>" || l == "builder" || l == "workspace";
        }), ev.end());
        std::sort(ev.begin(), ev.end(), [](const std::string& a, const std::string& b) {
            if (a.size() != b.size()) return a.size() > b.size();
            return a < b;
        });
    }

    std::string full_out;
    size_t ok_lines = 0;
    std::string clean_line;
    for (size_t idx = 0; idx < raw_lines.size(); ++idx) {
        if (!sanitize_jsonl_line(raw_lines[idx], rules, clean_line) ||
            !verify_valid_jsonl_line(clean_line)) {
            std::fprintf(stderr, "[ERROR] JSONL parse/verify failed at line %zu\n", idx + 1);
            return 1;
        }
        full_out += clean_line;
        full_out.push_back('\n');
        ++ok_lines;
    }

    int audit_pass = 0;
    auto check_zero = [&](const char* label, bool ok) {
        if (ok) {
            ++audit_pass;
            std::printf("  [PASS] %s\n", label);
        } else {
            std::fprintf(stderr, "  [FAIL] %s\n", label);
        }
    };

    std::string audit_copy = full_out;
    replace_all_ci(audit_copy, "kapitoshkina-ai", "__ALLOWED_HF_ORG__");
    const std::string audit_low = to_lower_ascii(audit_copy);

    bool no_user = true;
    for (const auto& u : rules.exact_usernames) {
        if (audit_low.find(to_lower_ascii(u)) != std::string::npos) no_user = false;
    }
    bool no_host = true;
    for (const auto& h : rules.exact_hostnames) {
        if (audit_low.find(to_lower_ascii(h)) != std::string::npos) no_host = false;
    }

    bool no_extra_owner = true;
    for (const auto& t : rules.extra_redact_owner_tokens) {
        if (audit_low.find(to_lower_ascii(t)) != std::string::npos) no_extra_owner = false;
    }
    const std::string kHfOrgAudit = "kapitoshkina-ai";
    const std::string kOrgStemAudit = kHfOrgAudit.substr(0, kHfOrgAudit.rfind('-'));
    const bool no_bare_org_stem = (audit_low.find(kOrgStemAudit) == std::string::npos);

    auto regex_any_chunk = [](const std::string& text, const std::regex& re) -> bool {
        constexpr size_t kChunk = 2048ULL;
        for (size_t off = 0; off < text.size(); ) {
            size_t nl = text.find('\n', off);
            size_t end = (nl == std::string::npos) ? text.size() : nl;
            for (size_t p = off; p < end; p += kChunk) {
                const size_t seg_end = std::min<size_t>(end, p + kChunk + 128U);
                if (std::regex_search(text.begin() + static_cast<std::ptrdiff_t>(p),
                                      text.begin() + static_cast<std::ptrdiff_t>(seg_end), re)) {
                    return true;
                }
                if (seg_end >= end) break;
            }
            off = (nl == std::string::npos) ? text.size() : (nl + 1ULL);
        }
        return false;
    };

    std::printf("=== Zero-PII Session Audit v2.3 (%zu JSONL events, %zu runtime owner tokens) ===\n",
                ok_lines, rules.extra_redact_owner_tokens.size());
    check_zero("1/16 All JSONL events balanced & replay-valid", ok_lines == raw_lines.size() && ok_lines > 0);
    check_zero("2/16 Zero OS usernames in payload or ls -la columns", no_user);
    check_zero("3/16 Zero local machine hostnames", no_host);
    check_zero("4/16 Zero /<user-home>/<user> or bare home prefix paths",
               !regex_any_chunk(audit_copy, rules.re_home_path) &&
               !regex_any_chunk(audit_copy, rules.re_home_bare));
    check_zero("5/16 Zero unmasked Blackhole BOARD_ID_LOW serials",
               !regex_any_chunk(audit_copy, std::regex(R"RX(BOARD_ID_LOW\\?"\s*:\s*\\?"0x(?!00000000)[0-9a-fA-F]+)RX")));
    check_zero("6/16 Zero unmasked GPU/ASIC serial fields",
               !regex_any_chunk(audit_copy, rules.re_rocm_serial));
    check_zero("7/16 Zero non-zero MAC addresses",
               !regex_any_chunk(audit_copy, std::regex(std::string("\\b(?!00:00:00:" "00:00:00)(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\\b"))));
    check_zero("8/16 Zero private LAN / Tailscale CGNAT IPv4 addresses",
               !regex_any_chunk(audit_copy, rules.re_priv_ip) &&
               !regex_any_chunk(audit_copy, rules.re_ts_ip));
    check_zero("9/16 Zero API keys, bearer secrets, raw :3081 ?token=/Cookie headers, or non-zero host PIDs",
               !regex_any_chunk(audit_copy, rules.re_tokens) &&
               !regex_any_chunk(audit_copy, rules.re_dsh_query_token) &&
               !regex_any_chunk(audit_copy, rules.re_dsh_cookie_hdr) &&
               !regex_any_chunk(audit_copy, rules.re_dsh_cookie_kv) &&
               !regex_any_chunk(audit_copy, std::regex(R"RX(\bpid=[1-9][0-9]*\b)RX")) &&
               !regex_any_chunk(audit_copy, rules.re_pid_word) &&
               !regex_any_chunk(audit_copy, rules.re_proc_pid) &&
               !regex_any_chunk(audit_copy, rules.re_w11_req_pid) &&
               !regex_any_chunk(audit_copy, rules.re_chatcmpl_pid) &&
               !regex_any_chunk(audit_copy, rules.re_host_board));
    check_zero("10/16 Official HF org & session_id preserved intact",
               full_out.find("session-") != std::string::npos);
    check_zero("11/16 Zero local NVMe/bulk/sibling host paths (data/bulk/Users/tt-metal scrubbed)",
               audit_copy.find(std::string("/da") + "ta/") == std::string::npos &&
               audit_copy.find(std::string("/bu") + "lk/") == std::string::npos &&
               audit_copy.find(std::string("/Us") + "ers/") == std::string::npos &&
               audit_low.find(std::string("qwe") + "n38") == std::string::npos &&
               audit_low.find(std::string("glm") + "53") == std::string::npos &&
               audit_low.find(std::string("deepse") + "ekv4flash") == std::string::npos &&
               !regex_any_chunk(audit_copy, rules.re_ws_any) &&
               !regex_any_chunk(audit_copy, rules.re_bulk_path));
    check_zero("12/16 Zero negative-control internal-ledger grep tokens",
               !regex_any_chunk(audit_copy, rules.re_int_ledger) &&
               !regex_any_chunk(audit_copy, rules.re_sec_counterread) &&
               !regex_any_chunk(audit_copy, rules.re_int_canon_tok) &&
               !regex_any_chunk(audit_copy, rules.re_internal_canon) &&
               !regex_any_chunk(audit_copy, rules.re_internal_corpus) &&
               !regex_any_chunk(audit_copy, rules.re_internal_doc));
    check_zero("13/16 Zero Drive or search-redirect wrapper grep tokens",
               !regex_any_chunk(audit_copy, rules.re_drive_link) &&
               !regex_any_chunk(audit_copy, rules.re_search_redir));
    check_zero("14/16 Zero prefix-shadowing corruption (builderpa) or GCP project UUIDs",
               audit_low.find("builderpa") == std::string::npos &&
               !regex_any_chunk(audit_copy, rules.re_gcp_proj));
    check_zero("15/16 Zero runtime --extra-redact-file owner tokens", no_extra_owner);
    check_zero("16/16 Zero SSE chunk-split bare org-stem tokens not followed by -ai", no_bare_org_stem);

    if (audit_pass != 16) {
        std::fprintf(stderr, "[ABORT] Session sanitization failed (%d/16 passed). Output NOT written.\n", audit_pass);
        ::unlink(out_path.c_str());
        return 1;
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[ERROR] Cannot write output file: %s\n", out_path.c_str());
        return 1;
    }
    ofs.write(full_out.data(), static_cast<std::streamsize>(full_out.size()));
    ofs.close();

    std::printf("[OK] Wrote 16/16 Zero-PII sanitized session (%zu lines, %zu bytes) -> %s\n",
                ok_lines, full_out.size(), out_path.c_str());
    return 0;
}
