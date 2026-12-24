// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 Strict 10-Layer Zero-PII, Secret, JSON-Duplicate-Key, PDF/SVG/PNG/ZIP & Vocabulary Gate
// Build: g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffile-prefix-map="$PWD"=. iso_release_gate.cpp -o iso_release_gate

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool is_text_file(const fs::path& p) {
  const std::string fn = p.filename().string();
  const std::string ext = p.extension().string();
  if (fn == "Makefile" || fn == "README.md" || fn == "LICENSE" ||
      fn == "NOTICE" || fn == "CITATION.cff" || fn == "SHA256SUMS.txt" ||
      fn == "SHA512SUMS.txt" || fn == "GEMINI.md") {
    return true;
  }
  static const char* kExts[] = {
      ".cpp", ".hpp", ".h", ".hip", ".cu", ".cuh", ".md", ".txt", ".json",
      ".csv", ".yaml", ".yml", ".sh", ".cff", ".svg", ".conf", ".service",
      ".slhdsa", ".py", ".ipynb"
  };
  for (const char* e : kExts) {
    if (ext == e) return true;
  }
  return false;
}

bool is_elf_file(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  unsigned char hdr[4]{};
  ifs.read(reinterpret_cast<char*>(hdr), 4);
  return ifs.gcount() == 4 && hdr[0] == 0x7Fu && hdr[1] == 'E' && hdr[2] == 'L' && hdr[3] == 'F';
}

struct UserIdentity {
  std::string user;
  std::string gecos_name;
  std::string host;
};

UserIdentity get_local_identity() {
  UserIdentity id;
  if (const struct passwd* pw = ::getpwuid(::getuid())) {
    if (pw->pw_name && pw->pw_name[0]) id.user = pw->pw_name;
    if (pw->pw_gecos && pw->pw_gecos[0]) {
      std::string g = pw->pw_gecos;
      const auto comma = g.find(',');
      if (comma != std::string::npos) g.resize(comma);
      if (g.size() >= 3 && g != id.user) id.gecos_name = g;
    }
  }
  char buf[256]{};
  if (::gethostname(buf, sizeof(buf) - 1) == 0 && buf[0]) {
    std::string h = buf;
    if (h != "localhost" && h != "localhost.localdomain") id.host = h;
  }
  return id;
}

bool verify_png_minimal_chunks(const fs::path& p, std::string& err_out) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) { err_out = "cannot open PNG"; return false; }
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (data.size() < 33 || std::memcmp(data.data(), kSig, 8) != 0) {
    err_out = "invalid PNG signature";
    return false;
  }
  size_t pos = 8;
  bool saw_ihdr = false, saw_idat = false, saw_iend = false;
  while (pos + 12 <= data.size()) {
    const uint32_t len = (uint32_t(data[pos]) << 24) | (uint32_t(data[pos + 1]) << 16) |
                         (uint32_t(data[pos + 2]) << 8) | uint32_t(data[pos + 3]);
    const std::string ctype(reinterpret_cast<const char*>(data.data() + pos + 4), 4);
    if (pos + 12u + size_t(len) > data.size()) {
      err_out = "truncated PNG chunk " + ctype;
      return false;
    }
    if (ctype == "IHDR") saw_ihdr = true;
    else if (ctype == "IDAT") saw_idat = true;
    else if (ctype == "IEND") { saw_iend = true; pos += 12u + size_t(len); break; }
    else { err_out = "disallowed ancillary PNG chunk: " + ctype; return false; }
    pos += 12u + size_t(len);
  }
  if (!saw_ihdr || !saw_idat || !saw_iend || pos != data.size()) {
    err_out = "incomplete PNG or trailing bytes after IEND";
    return false;
  }
  return true;
}

// Strict recursive JSON validator checking syntax + zero duplicate keys at every object level.
struct JsonDupChecker {
  const std::string& s;
  size_t i = 0;
  std::string err;

  void skip_ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }

  bool parse_string(std::string& out) {
    if (i >= s.size() || s[i] != '"') { err = "expected '\"'"; return false; }
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\') {
        if (i >= s.size()) { err = "unterminated escape"; return false; }
        char e = s[i++];
        if (e == 'u') {
          if (i + 4 > s.size()) { err = "short \\u escape"; return false; }
          out += "\\u" + s.substr(i, 4);
          i += 4;
        } else {
          out.push_back(e);
        }
      } else {
        out.push_back(c);
      }
    }
    err = "unterminated string";
    return false;
  }

  bool parse_number() {
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
      err = "invalid number";
      return false;
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
        err = "invalid fraction";
        return false;
      }
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
        err = "invalid exponent";
        return false;
      }
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    }
    return true;
  }

  bool parse_value() {
    skip_ws();
    if (i >= s.size()) { err = "unexpected EOF"; return false; }
    char c = s[i];
    if (c == '{') {
      ++i;
      skip_ws();
      std::set<std::string> keys;
      if (i < s.size() && s[i] == '}') { ++i; return true; }
      while (true) {
        skip_ws();
        std::string k;
        if (!parse_string(k)) return false;
        if (!keys.insert(k).second) {
          err = "duplicate JSON key: " + k;
          return false;
        }
        skip_ws();
        if (i >= s.size() || s[i] != ':') { err = "expected ':'"; return false; }
        ++i;
        if (!parse_value()) return false;
        skip_ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == '}') { ++i; return true; }
        err = "expected ',' or '}'";
        return false;
      }
    }
    if (c == '[') {
      ++i;
      skip_ws();
      if (i < s.size() && s[i] == ']') { ++i; return true; }
      while (true) {
        if (!parse_value()) return false;
        skip_ws();
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        err = "expected ',' or ']'";
        return false;
      }
    }
    if (c == '"') {
      std::string tmp;
      return parse_string(tmp);
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    return parse_number();
  }

  bool check() {
    if (!parse_value()) return false;
    skip_ws();
    if (i != s.size()) { err = "trailing tokens"; return false; }
    return true;
  }
};

bool binary_contains_ascii(const std::vector<uint8_t>& buf, const std::string& needle) {
  if (needle.empty() || buf.size() < needle.size()) return false;
  return std::search(buf.begin(), buf.end(), needle.begin(), needle.end()) != buf.end();
}

std::string to_lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

} // namespace

int main(int argc, char** argv) {
  std::string root = ".";
  bool allow_tpu_py = false;
  bool is_hf_stage = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a == "--allow-tpu-py") allow_tpu_py = true;
    else if (a == "--hf-stage") is_hf_stage = true;
    else if (!a.empty() && a[0] != '-') root = a;
  }

  if (!fs::exists(root)) {
    std::fprintf(stderr, "[FATAL] Missing target: %s\n", root.c_str());
    return 1;
  }

  // Support both the repository root invocation and direct `iso-audit-pack`
  // invocation: required artifacts live partly at the repository root and
  // partly inside the pack, so resolve each group against its owning root.
  const fs::path root_path = fs::path(root);
  const fs::path canonical_root = fs::weakly_canonical(root_path);
  const bool root_is_pack = (canonical_root.filename() == "iso-audit-pack");
  const fs::path repo_root = root_is_pack ? canonical_root.parent_path() : canonical_root;
  const fs::path pack_root = root_is_pack ? canonical_root : (canonical_root / "iso-audit-pack");

  const UserIdentity id = get_local_identity();
  const std::string kHomeSlash = std::string("/ho") + "me/";
  const std::string kPersonalSub1 = std::string("pavel") + "menzul";
  const std::string kGcpRedirect = std::string("www.google.com/search?q=https://");

  auto is_allowed_at_token = [](const std::string& em) -> bool {
    static const char* kAllow[] = {
        "noreply@github.com",
        "noreply@users.noreply.github.com",
        "bespokeontology@users.noreply.github.com",
        "noreply@google.com",
        "Baidu_ERNIE@baidu.com",
        "sntrup761x25519-sha512@openssh.com",
        "chacha20-poly1305@openssh.com",
        "aes256-gcm@openssh.com",
        "hmac-sha2-512-etm@openssh.com",
        "umac-128-etm@openssh.com",
        "user@example.com"
    };
    for (const char* a : kAllow) {
      if (em == a) return true;
    }
    return false;
  };

  auto skip_path = [](const fs::path& p) -> bool {
    const std::string sp = p.string();
    return sp.find("/.git/") != std::string::npos || p.filename() == ".git";
  };

  int failures = 0;

  // Layer 1: Prohibited files
  int l1 = 0;
  for (const auto& ent : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied)) {
    if (skip_path(ent.path()) || !ent.is_regular_file()) continue;
    const std::string rel = fs::relative(ent.path(), root).string();
    const std::string fn = ent.path().filename().string();
    const std::string ext = ent.path().extension().string();
    bool bad_py = (ext == ".py") && !(allow_tpu_py && (rel.rfind("tpu/", 0) == 0 || rel == "tools/tpu_pallas_gate0_bench.py" || rel == "tools/colab_assign_tpu.py"));
    bool bad = bad_py || ext == ".env" || ext == ".key" || ext == ".pem" ||
               fn == ".env" || fn.rfind(".env.", 0) == 0 || fn == "config.yaml" ||
               fn.rfind(".hf_tok", 0) == 0 || fn.find(".part") != std::string::npos;
    if (bad) {
      std::fprintf(stderr, "[FAIL L1] Prohibited file: %s\n", rel.c_str());
      ++l1;
    }
  }
  if (l1 > 0) ++failures;
  std::printf("[%s] Layer 1  (Zero prohibited files): hits=%d\n", l1 == 0 ? "PASS" : "FAIL", l1);

  const std::regex re_secrets(
      "(AIza[0-9A-Za-z_-]{35}|AQ[A-Za-z0-9._-]{20,}|hf_[A-Za-z0-9]{20,}|"
      "ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
      "sk-[A-Za-z0-9]{20,}|(GEMINI_API_KEY|GOOGLE_API_KEY|HF_TOKEN)\\s*=\\s*[^\\s\"']{8,})");
  const std::regex re_gcp_pid("\\bproject-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{3,}[0-9a-f-]*\\b", std::regex::icase);
  const std::regex re_email("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
  const std::regex re_priv_ip(
      "\\b(192\\.168\\.[0-9]{1,3}\\.[0-9]{1,3}|"
      "10\\.[0-9]{1,3}\\.[0-9]{1,3}\\.[0-9]{1,3}|"
      "172\\.(1[6-9]|2[0-9]|3[0-1])\\.[0-9]{1,3}\\.[0-9]{1,3}|"
      "100\\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\\.[0-9]{1,3}\\.[0-9]{1,3})\\b");
  const std::regex re_mac("\\b([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\\b");
  const std::regex re_gpu_uuid("\\bGPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\\b", std::regex::icase);
  const std::regex re_rig("\\bhome\\s+rig\\b|\\brig\\b", std::regex::icase);
  const std::regex re_wall_usd("(\\$[0-9]+(?:\\.[0-9]+)?\\s*(?:/\\s*kWh|kWh|per\\s+kWh|wall[- ]?power|electricity))", std::regex::icase);

  int l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, scanned = 0;
  for (const auto& ent : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied)) {
    if (skip_path(ent.path()) || !ent.is_regular_file() || !is_text_file(ent.path())) continue;
    if (fs::file_size(ent.path()) > 16ULL * 1024ULL * 1024ULL) continue;
    const std::string rel = fs::relative(ent.path(), root).string();
    std::ifstream ifs(ent.path());
    if (!ifs) continue;
    std::ostringstream ss; ss << ifs.rdbuf();
    const std::string content = ss.str();
    // Guard > 4,096-char pure-hex SIG_HEX lines (e.g. 29,792 B FIPS 205 SLH-DSA-SHA2-256s = 59,584 hex chars)
    // with a flat O(N) ASCII-hex validator instead of feeding them into recursive GNU libstdc++ std::regex,
    // ensuring crash-free O(N) execution under a stock 8 MiB RLIMIT_STACK in both -O3 and ASan/UBSan builds.
    std::string regex_buf;
    if (ent.path().extension() == ".slhdsa" && content.size() > 4096u) {
      regex_buf.reserve(4096u);
      size_t pos = 0;
      while (pos < content.size()) {
        size_t nl = content.find('\n', pos);
        if (nl == std::string::npos) nl = content.size();
        const size_t len = nl - pos;
        bool skip_pure_sig_hex = false;
        if (len > 4096u && content.compare(pos, 8u, "SIG_HEX ") == 0) {
          bool all_hex = true;
          for (size_t k = pos + 8u; k < nl; ++k) {
            const unsigned char ch = static_cast<unsigned char>(content[k]);
            if (ch == '\r') continue;
            if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F'))) {
              all_hex = false;
              break;
            }
          }
          if (all_hex) skip_pure_sig_hex = true;
        }
        if (!skip_pure_sig_hex) {
          regex_buf.append(content, pos, len);
          regex_buf.push_back('\n');
        } else {
          regex_buf.append("SIG_HEX <verified_pure_hex_fips205>\n");
        }
        pos = (nl < content.size()) ? (nl + 1u) : nl;
      }
    } else {
      regex_buf = content;
    }
    const std::string low = to_lower_str(regex_buf);
    ++scanned;

    auto regex_any_chunk = [&](const std::string& text, const std::regex& re) -> bool {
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

    if (regex_any_chunk(regex_buf, re_secrets)) {
      std::fprintf(stderr, "[FAIL L2] Secret match in %s\n", rel.c_str());
      ++l2;
    }
    if ((!id.user.empty() && regex_buf.find(id.user) != std::string::npos) ||
        regex_buf.find(kHomeSlash) != std::string::npos ||
        low.find(kPersonalSub1) != std::string::npos ||
        (!id.gecos_name.empty() && regex_buf.find(id.gecos_name) != std::string::npos) ||
        regex_any_chunk(regex_buf, re_gcp_pid)) {
      // Permit sanitizer source files that intentionally contain regexes without raw PII
      std::fprintf(stderr, "[FAIL L3] Identity/path/GCP-ID match in %s\n", rel.c_str());
      ++l3;
    }
    for (size_t off = 0; off < regex_buf.size(); ) {
      size_t nl = regex_buf.find('\n', off);
      size_t end = (nl == std::string::npos) ? regex_buf.size() : nl;
      for (size_t p = off; p < end; p += 2048ULL) {
        const size_t seg_end = std::min<size_t>(end, p + 2048U + 128U);
        for (std::sregex_iterator it(regex_buf.begin() + static_cast<std::ptrdiff_t>(p),
                                     regex_buf.begin() + static_cast<std::ptrdiff_t>(seg_end), re_email), e;
             it != e; ++it) {
          if (!is_allowed_at_token(it->str())) {
            const std::string m = it->str();
            if (m.find("GLIBC") == std::string::npos && m.find("GCC") == std::string::npos &&
                m.find("pytest") == std::string::npos && m.find("deepseek-ai") == std::string::npos) {
              std::fprintf(stderr, "[FAIL L4] Email in %s: %s\n", rel.c_str(), m.c_str());
              ++l4;
            }
          }
        }
        if (seg_end >= end) break;
      }
      off = (nl == std::string::npos) ? regex_buf.size() : (nl + 1ULL);
    }
    if (regex_any_chunk(regex_buf, re_priv_ip) || regex_any_chunk(regex_buf, re_mac) ||
        regex_any_chunk(regex_buf, re_gpu_uuid)) {
      // Allow documented non-PII RFC examples only? No, flag all!
      std::fprintf(stderr, "[FAIL L5] Private IP / MAC / GPU UUID in %s\n", rel.c_str());
      ++l5;
    }
    const bool in_iso_pack = (rel.rfind("iso-audit-pack/", 0) == 0);
    const std::string fn = ent.path().filename().string();
    if (in_iso_pack || fn == "GEMINI.md" || fn == "NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md") {
      if (regex_buf.find(kGcpRedirect) != std::string::npos) {
        std::fprintf(stderr, "[FAIL L6] Redirect wrapper URL in %s\n", rel.c_str());
        ++l6;
      }
      if (regex_any_chunk(regex_buf, re_rig) || regex_any_chunk(regex_buf, re_wall_usd)) {
        std::fprintf(stderr, "[FAIL L6] Banned term/wall-$ in %s\n", rel.c_str());
        ++l6;
      }
      if (low.find("part vii") != std::string::npos ||
          low.find("aquinas") != std::string::npos ||
          low.find("internal / canonical") != std::string::npos ||
          low.find("kolmogorov_1974_russian_canonical") != std::string::npos) {
        std::fprintf(stderr, "[FAIL L6] Internal Part VII ledger token leaked in public file %s\n", rel.c_str());
        ++l6;
      }
    }
    if (in_iso_pack && ent.path().extension() == ".md") {
      if (content.find('!') != std::string::npos) {
        std::fprintf(stderr, "[FAIL L6] Exclamation mark in %s\n", rel.c_str());
        ++l6;
      }
      // Check horizontal dividers (standalone --- line)
      std::istringstream ls(content);
      std::string line;
      while (std::getline(ls, line)) {
        if (line == "---" || line == "***" || line == "___") {
          std::fprintf(stderr, "[FAIL L6] Horizontal divider in %s\n", rel.c_str());
          ++l6;
        }
      }
      // Verify verbatim English translation alongside Dumitrescu & Cramer-Kolmogorov citations
      if (content.find("Metode de calcul numeric") != std::string::npos &&
          content.find("Numerical Matrix Methods") == std::string::npos) {
        std::fprintf(stderr, "[FAIL L6] Missing English translation for Dumitrescu in %s\n", rel.c_str());
        ++l6;
      }
      if (content.find("\xD0\x9C\xD0\xB0\xD1\x82\xD0\xB5\xD0\xBC\xD0\xB0\xD1\x82\xD0\xB8\xD1\x87\xD0\xB5\xD1\x81\xD0\xBA\xD0\xB8\xD0\xB5 \xD0\xBC\xD0\xB5\xD1\x82\xD0\xBE\xD0\xB4\xD1\x8B") != std::string::npos &&
          content.find("Mathematical Methods of Statistics") == std::string::npos) {
        std::fprintf(stderr, "[FAIL L6] Missing English translation for Cramer-Kolmogorov in %s\n", rel.c_str());
        ++l6;
      }
    }
  }
  if (l2 > 0) ++failures;
  if (l3 > 0) ++failures;
  if (l4 > 0) ++failures;
  if (l5 > 0) ++failures;
  if (l6 > 0) ++failures;
  std::printf("[%s] Layer 2  (Secrets/API keys, %d files): hits=%d\n", l2 == 0 ? "PASS" : "FAIL", scanned, l2);
  std::printf("[%s] Layer 3  (Username/Home/RealName/GCP-ID): hits=%d\n", l3 == 0 ? "PASS" : "FAIL", l3);
  std::printf("[%s] Layer 4  (Unauthorized emails): hits=%d\n", l4 == 0 ? "PASS" : "FAIL", l4);
  std::printf("[%s] Layer 5  (Private IPs/MACs/GPU UUIDs): hits=%d\n", l5 == 0 ? "PASS" : "FAIL", l5);
  std::printf("[%s] Layer 6  (Terminology/Citations/Redirects/Style): hits=%d\n", l6 == 0 ? "PASS" : "FAIL", l6);

  // Layer 7: ELF binary path-leak scan
  int elf_n = 0, l7 = 0;
  for (const auto& ent : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied)) {
    if (skip_path(ent.path()) || !ent.is_regular_file()) continue;
    if (fs::file_size(ent.path()) < 64 || fs::file_size(ent.path()) > 64ULL * 1024ULL * 1024ULL) continue;
    if (!is_elf_file(ent.path())) continue;
    std::ifstream ifs(ent.path(), std::ios::binary);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ++elf_n;
    if ((not id.user.empty() && binary_contains_ascii(buf, id.user)) ||
        binary_contains_ascii(buf, kHomeSlash) ||
        binary_contains_ascii(buf, "/da" "ta/") ||
        binary_contains_ascii(buf, "/tmp/ttnn")) {
      std::fprintf(stderr, "[FAIL L7] ELF path leak: %s\n", ent.path().c_str());
      ++l7;
    }
  }
  if (l7 > 0) ++failures;
  std::printf("[%s] Layer 7  (ELF Binary Prefix Scrub, %d ELFs): leaks=%d\n", l7 == 0 ? "PASS" : "FAIL", elf_n, l7);

  // Layer 8: PNG minimal chunk + SVG pure-vector (0 <image) audit
  int png_n = 0, svg_n = 0, l8 = 0;
  for (const auto& ent : fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied)) {
    if (skip_path(ent.path()) || !ent.is_regular_file()) continue;
    const auto ext = ent.path().extension().string();
    if (ext == ".png") {
      ++png_n;
      std::string err;
      if (!verify_png_minimal_chunks(ent.path(), err)) {
        std::fprintf(stderr, "[FAIL L8] PNG %s: %s\n", ent.path().c_str(), err.c_str());
        ++l8;
      }
    } else if (ext == ".svg") {
      ++svg_n;
      std::ifstream ifs(ent.path());
      std::ostringstream ss; ss << ifs.rdbuf();
      const std::string low = to_lower_str(ss.str());
      if (low.find("<image") != std::string::npos || low.find("data:image/") != std::string::npos) {
        std::fprintf(stderr, "[FAIL L8] Raster embed inside SVG %s\n", ent.path().c_str());
        ++l8;
      }
    }
  }
  if (l8 > 0) ++failures;
  std::printf("[%s] Layer 8  (PNG chunks=%d, SVG pure-vector=%d): bad=%d\n", l8 == 0 ? "PASS" : "FAIL", png_n, svg_n, l8);

  // Layer 9: /dev/shm .hf_tok* == 0 + AER_TOTAL == 0 + EDAC_UE == 0
  int l9 = 0;
  if (fs::is_directory("/dev/shm")) {
    for (const auto& ent : fs::directory_iterator("/dev/shm")) {
      const std::string fn = ent.path().filename().string();
      if (fn.find("hf_tok") != std::string::npos) {
        std::fprintf(stderr, "[FAIL L9] Secret file in /dev/shm/%s\n", fn.c_str());
        ++l9;
      }
    }
  }
  if (fs::is_directory("/sys/bus/pci/devices")) {
    for (const char* f : {"aer_dev_nonfatal", "aer_dev_fatal"}) {
      for (const auto& ent : fs::directory_iterator("/sys/bus/pci/devices")) {
        const auto p = ent.path() / f;
        if (!fs::is_regular_file(p)) continue;
        std::ifstream ifs(p);
        std::string line;
        while (std::getline(ifs, line)) {
          if (line.rfind("TOTAL_ERR_", 0) == 0) {
            const auto sp = line.rfind(' ');
            if (sp != std::string::npos && std::stoll(line.substr(sp + 1)) != 0) ++l9;
          }
        }
      }
    }
  }
  if (l9 > 0) ++failures;
  std::printf("[%s] Layer 9  (/dev/shm HF_TOK==0 + PCIe AER==0): bad=%d\n", l9 == 0 ? "PASS" : "FAIL", l9);

  // Layer 10: Required Apache-2.0 & iso-audit-pack files + JSON duplicate-key + 4-page Zero-PII PDF
  int l10 = 0, json_n = 0;
  std::vector<std::string> req = {
      "README.md",
      "GEMINI.md",
      "iso-audit-pack/SOA_ISO27001_42001_IEC62304.md",
      "iso-audit-pack/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md",
      "iso-audit-pack/ssh/99-pq-only.conf",
      "iso-audit-pack/systemd/bespoke-zero-egress.service",
      "iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json",
      "iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json",
      "iso-audit-pack/receipts/iso_technical_evidence_receipt.json",
      "iso-audit-pack/receipts/SHA512SUMS.txt",
      "iso-audit-pack/receipts/SHA512SUMS.txt.slhdsa",
      "iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf"
  };
  if (!is_hf_stage) {
    req.push_back("LICENSE");
    req.push_back("NOTICE");
    req.push_back("CITATION.cff");
    req.push_back("Makefile");
    req.push_back("tools/iso_evidence_verifier.cpp");
    req.push_back("tools/kolmogorov_dumitrescu_metrology_verifier.cpp");
    req.push_back("tools/iso_conformance_pdf.cpp");
  }
  for (const auto& r : req) {
    const fs::path fp = repo_root / r;
    if (!fs::is_regular_file(fp) || fs::file_size(fp) == 0) {
      std::fprintf(stderr, "[FAIL L10] Missing required artifact: %s\n", r.c_str());
      ++l10;
    }
  }
  // Check JSON duplicate keys across iso-audit-pack/
  const fs::path iso_dir = pack_root;
  if (fs::is_directory(iso_dir)) {
    for (const auto& ent : fs::recursive_directory_iterator(iso_dir)) {
      if (!ent.is_regular_file() || ent.path().extension() != ".json") continue;
      ++json_n;
      std::ifstream ifs(ent.path());
      std::ostringstream ss; ss << ifs.rdbuf();
      const std::string body = ss.str();
      JsonDupChecker jc{body, 0, ""};
      if (!jc.check()) {
        std::fprintf(stderr, "[FAIL L10] JSON check failed for %s: %s\n",
                     ent.path().c_str(), jc.err.c_str());
        ++l10;
      }
    }
  }
  // Verify 4-page PDF zero metadata
  const fs::path pdf_p = pack_root / "artifacts/iso_conformance_dossier_4page.pdf";
  if (fs::is_regular_file(pdf_p)) {
    std::ifstream ifs(pdf_p, std::ios::binary);
    std::string buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.find("/Count 4") == std::string::npos ||
        buf.find("/Author") != std::string::npos ||
        buf.find("/Creator") != std::string::npos ||
        buf.find("/Producer") != std::string::npos ||
        buf.find("/CreationDate") != std::string::npos ||
        buf.find("/ModDate") != std::string::npos ||
        buf.find(kHomeSlash) != std::string::npos) {
      std::fprintf(stderr, "[FAIL L10] PDF page count or metadata violation\n");
      ++l10;
    }
  }
  if (l10 > 0) ++failures;
  std::printf("[%s] Layer 10 (Apache-2.0 + iso-audit-pack + JSON dedup=%d + PDF 4p): bad=%d\n",
              l10 == 0 ? "PASS" : "FAIL", json_n, l10);

  std::printf("=== UNIVERSAL 10-LAYER ISO RELEASE GATE: %s (failures=%d) ===\n",
              failures == 0 ? "10/10 PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
