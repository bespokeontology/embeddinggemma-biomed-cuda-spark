// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 DeepSeek Harness Sanitized Session JSONL -> Readable Zero-Exclamation Markdown Replay & DHF Manifest.
// Zero Python anywhere. Compiles cleanly under -std=c++17 -O3 -Wall -Wextra -Werror.

#include "../mi50/dsv41_json.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

std::string clip_text(const std::string& s, size_t max_chars) {
    if (s.size() <= max_chars) return s;
    const size_t head = max_chars * 2u / 3u;
    const size_t tail = max_chars - head;
    return s.substr(0, head) + "\n... [truncated " + std::to_string(s.size() - max_chars) +
           " chars; full verbatim payload in session.jsonl] ...\n" +
           s.substr(s.size() - tail);
}

// Neutralize prose exclamation marks and standalone horizontal rules so the rendered DHF replay
// stays strictly compliant with the 10-layer lexical gate.
std::string scrub_md_prose(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    size_t i = 0;
    while (i < in.size()) {
        size_t nl = in.find('\n', i);
        size_t end = (nl == std::string::npos) ? in.size() : nl;
        std::string line = in.substr(i, end - i);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string trimmed = line;
        while (!trimmed.empty() && (trimmed.front() == ' ' || trimmed.front() == '\t')) trimmed.erase(trimmed.begin());
        while (!trimmed.empty() && (trimmed.back() == ' ' || trimmed.back() == '\t')) trimmed.pop_back();
        const bool is_hr = (trimmed.size() >= 3u) &&
            (trimmed.find_first_not_of('-') == std::string::npos ||
             trimmed.find_first_not_of('*') == std::string::npos ||
             trimmed.find_first_not_of('_') == std::string::npos);
        if (is_hr) {
            line.clear();
        } else {
            for (char& c : line) {
                if (c == '!') c = '.';
            }
        }
        out += line;
        if (nl != std::string::npos) out.push_back('\n');
        i = (nl == std::string::npos) ? in.size() : (nl + 1u);
    }
    return out;
}

struct StepRecord {
    int turn = 1;
    int step = 0;
    int64_t input_tokens = 0;
    int64_t output_tokens = 0;
    int64_t cache_read_tokens = 0;
    int64_t t_start_ms = 0;
    int64_t t_end_ms = 0;
    std::string reasoning;
    std::string text;
    struct ToolCall {
        std::string id;
        std::string name;
        std::string arguments;
        std::string result;
    };
    std::vector<ToolCall> calls;
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <sanitized_session.jsonl> <output_replay.md> [--manifest <out.json>] [--release-tag <tag>]\n", argv[0]);
        return 2;
    }
    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];
    std::string manifest_path;
    std::string release_tag = "v1.1.0-wave11-1m-kolmogorov-dumitrescu";
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--manifest" && i + 1 < argc) manifest_path = argv[++i];
        else if (a == "--release-tag" && i + 1 < argc) release_tag = argv[++i];
    }

    std::ifstream ifs(in_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[ERROR] Cannot open %s\n", in_path.c_str());
        return 1;
    }

    std::string session_id;
    std::string title;
    std::vector<std::string> user_prompts;
    std::string finish_reason = "completed";
    int64_t created_ms = 0;
    int64_t ended_ms = 0;
    uint64_t total_lines = 0;
    uint64_t total_bytes = 0;
    int64_t turns_started = 0;
    int64_t turns_completed = 0;
    int64_t compactions = 0;
    int64_t reasoning_blocks = 0;
    int64_t reasoning_stream_events = 0;

    std::map<std::pair<int, int>, StepRecord> steps;
    std::map<std::string, std::pair<std::pair<int, int>, size_t>> call_index;

    std::string line;
    while (std::getline(ifs, line)) {
        total_bytes += uint64_t(line.size()) + 1ULL;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        ++total_lines;
        if (line.find("\"type\":\"reasoning-chunks\"") != std::string::npos ||
            line.find("\"type\":\"reasoning-delta\"") != std::string::npos) {
            ++reasoning_stream_events;
        }
        if (line.find("\"type\":\"session/compact\"") != std::string::npos) {
            ++compactions;
        }
        if (line.find("\"type\":\"assistant/chunk\"") != std::string::npos &&
            line.find("\"type\":\"usage\"") == std::string::npos) {
            continue;
        }
        dsv41::JsonValue obj;
        try {
            obj = dsv41::parse_json(line);
        } catch (...) {
            continue;
        }
        if (!obj.is_object()) continue;
        const auto* tptr = obj.find("type");
        const std::string typ = tptr ? tptr->as_str() : "";
        const auto* tsptr = obj.find("time");
        const int64_t ts = tsptr ? tsptr->as_int() : 0;
        const auto* dptr = obj.find("data");

        if (typ == "session") {
            if (const auto* idp = obj.find("id")) session_id = idp->as_str();
            if (const auto* cp = obj.find("createdAt")) created_ms = cp->as_int();
        } else if (typ == "session/title" && dptr) {
            if (const auto* tp = dptr->find("title")) title = tp->as_str();
        } else if (typ == "turn/start") {
            ++turns_started;
        } else if (typ == "turn/end") {
            ++turns_completed;
            ended_ms = ts;
            if (dptr) {
                if (const auto* rp = dptr->find("reason"); rp && rp->is_object()) {
                    if (const auto* kp = rp->find("kind")) finish_reason = kp->as_str();
                }
            }
        } else if (typ == "user/message" && dptr) {
            if (const auto* cp = dptr->find("content"); cp && cp->is_array()) {
                for (const auto& c : cp->arr_val) {
                    if (c.is_object()) {
                        const auto* bt = c.find("type");
                        const auto* txt = c.find("text");
                        if (bt && bt->as_str() == "text" && txt) {
                            const std::string t = txt->as_str();
                            if (t.find("Current runtime context.") != 0) {
                                user_prompts.push_back(t);
                                break;
                            }
                        }
                    }
                }
            }
        } else if (typ == "step/start" && dptr) {
            const int turn = int(dptr->find("turn") ? dptr->find("turn")->as_int(1) : 1);
            const int step = int(dptr->find("step") ? dptr->find("step")->as_int(0) : 0);
            auto& rec = steps[{turn, step}];
            rec.turn = turn;
            rec.step = step;
            rec.t_start_ms = ts;
        } else if (typ == "step/end" && dptr) {
            const int turn = int(dptr->find("turn") ? dptr->find("turn")->as_int(1) : 1);
            const int step = int(dptr->find("step") ? dptr->find("step")->as_int(0) : 0);
            auto& rec = steps[{turn, step}];
            rec.turn = turn;
            rec.step = step;
            rec.t_end_ms = ts;
        } else if (typ == "assistant/chunk" && dptr) {
            const int turn = int(dptr->find("turn") ? dptr->find("turn")->as_int(1) : 1);
            const int step = int(dptr->find("step") ? dptr->find("step")->as_int(0) : 0);
            if (const auto* ch = dptr->find("chunk"); ch && ch->is_object()) {
                const auto* ct = ch->find("type");
                const auto* u = ch->find("usage");
                if (ct && ct->as_str() == "usage" && u && u->is_object()) {
                    auto& rec = steps[{turn, step}];
                    rec.turn = turn;
                    rec.step = step;
                    if (const auto* p = u->find("inputTokens")) rec.input_tokens = p->as_int();
                    if (const auto* p = u->find("outputTokens")) rec.output_tokens = p->as_int();
                    if (const auto* p = u->find("cacheReadTokens")) rec.cache_read_tokens = p->as_int();
                }
            }
        } else if (typ == "assistant/message" && dptr) {
            const int turn = int(dptr->find("turn") ? dptr->find("turn")->as_int(1) : 1);
            const int step = int(dptr->find("step") ? dptr->find("step")->as_int(0) : 0);
            auto& rec = steps[{turn, step}];
            rec.turn = turn;
            rec.step = step;
            if (const auto* u = dptr->find("usage"); u && u->is_object()) {
                if (const auto* p = u->find("inputTokens")) rec.input_tokens = std::max(rec.input_tokens, p->as_int());
                if (const auto* p = u->find("outputTokens")) rec.output_tokens = std::max(rec.output_tokens, p->as_int());
                if (const auto* p = u->find("cacheReadTokens")) rec.cache_read_tokens = std::max(rec.cache_read_tokens, p->as_int());
            }
            if (const auto* msg = dptr->find("message"); msg && msg->is_object()) {
                if (const auto* cont = msg->find("content"); cont && cont->is_array()) {
                    for (const auto& blk : cont->arr_val) {
                        if (!blk.is_object()) continue;
                        const auto* bt = blk.find("type");
                        if (!bt) continue;
                        const std::string btype = bt->as_str();
                        if (btype == "reasoning") {
                            if (const auto* tx = blk.find("text")) {
                                if (!rec.reasoning.empty()) rec.reasoning += "\n";
                                rec.reasoning += tx->as_str();
                                ++reasoning_blocks;
                            }
                        } else if (btype == "text") {
                            if (const auto* tx = blk.find("text")) {
                                if (!rec.text.empty()) rec.text += "\n";
                                rec.text += tx->as_str();
                            }
                        } else if (btype == "tool-call") {
                            StepRecord::ToolCall tc;
                            if (const auto* p = blk.find("id")) tc.id = p->as_str();
                            if (const auto* p = blk.find("name")) tc.name = p->as_str();
                            if (const auto* p = blk.find("arguments")) tc.arguments = p->as_str();
                            const size_t idx = rec.calls.size();
                            rec.calls.push_back(std::move(tc));
                            if (!rec.calls[idx].id.empty()) {
                                call_index[rec.calls[idx].id] = {{turn, step}, idx};
                            }
                        }
                    }
                }
            }
        } else if (typ == "tool/result" && dptr) {
            if (const auto* msg = dptr->find("message"); msg && msg->is_object()) {
                if (const auto* cont = msg->find("content"); cont && cont->is_array()) {
                    for (const auto& blk : cont->arr_val) {
                        if (!blk.is_object()) continue;
                        const auto* cidp = blk.find("toolCallId");
                        if (!cidp) continue;
                        auto it = call_index.find(cidp->as_str());
                        if (it == call_index.end()) continue;
                        std::string rtxt;
                        if (const auto* ic = blk.find("content"); ic && ic->is_array()) {
                            for (const auto& item : ic->arr_val) {
                                if (item.is_object()) {
                                    if (const auto* tx = item.find("text")) {
                                        if (!rtxt.empty()) rtxt += "\n";
                                        rtxt += tx->as_str();
                                    }
                                }
                            }
                        }
                        steps[it->second.first].calls[it->second.second].result = std::move(rtxt);
                    }
                }
            }
        }
    }

    int64_t peak_ctx = 0;
    int64_t cum_toks = 0;
    int64_t tot_out = 0;
    int64_t tot_calls = 0;
    for (const auto& kv : steps) {
        const auto& s = kv.second;
        const int64_t step_tot = s.input_tokens + s.cache_read_tokens + s.output_tokens;
        peak_ctx = std::max(peak_ctx, step_tot);
        cum_toks += step_tot;
        tot_out += s.output_tokens;
        tot_calls += int64_t(s.calls.size());
    }

    std::ofstream ofs(out_path, std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "[ERROR] Cannot write %s\n", out_path.c_str());
        return 1;
    }
    ofs << "# DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 Autonomous Co-Engineering DHF Transcript Replay\n\n";
    ofs << "- **Release Tag:** `" << release_tag << "`\n";
    if (!session_id.empty()) ofs << "- **Session ID:** `" << session_id << "`\n";
    if (!title.empty()) ofs << "- **Title:** " << scrub_md_prose(title) << "\n";
    ofs << "- **Model:** `DeepSeek-V4.1-Flash-1214-WHT128-HLUT4` (`763B` logical architecture, `100%` `4.125 bpw` `WHT128-HLUT4` across `15,744 / 15,744` routed experts, lossless spine / `DeepSeek-ViT` / `196.6B` `Engram`, `1M` `CSA2`)\n";
    ofs << "- **Hardware:** Full-Gen4 `SB-M5-P3-224G` (`5x AMD Instinct MI50` `128 GiB` HBM2 + `3x Tenstorrent Blackhole P150A` `96 GiB` GDDR6 + `512 GiB` 8-channel `DDR4-3200` `AMD EPYC 7542`)\n";
    ofs << "- **Turns:** `" << turns_completed << "/" << turns_started << "` | **Steps:** `" << steps.size()
        << "` | **Tool Calls:** `" << tot_calls << "` | **Peak Single-Window Active KV:** `" << peak_ctx
        << "` tokens | **Cumulative Processed Tokens:** `" << cum_toks
        << "` tokens | **Total Generated Output:** `" << tot_out << "` tokens | **Compactions:** `" << compactions
        << "` | **Status:** `" << finish_reason << "`\n";
    if (created_ms > 0 && ended_ms > created_ms) {
        const double mins = double(ended_ms - created_ms) / 60000.0;
        char tbuf[64];
        std::snprintf(tbuf, sizeof(tbuf), "%.1f minutes", mins);
        ofs << "- **Wall Duration:** `" << tbuf << "`\n";
    }
    ofs << "\n## Co-Engineering Prompts\n\n";
    for (size_t i = 0; i < user_prompts.size(); ++i) {
        ofs << "### Turn " << (i + 1) << " Prompt\n\n```text\n" << scrub_md_prose(user_prompts[i]) << "\n```\n\n";
    }
    ofs << "## Step Telemetry Summary\n\n";
    ofs << "| Turn | Step | Input Tokens | Cache Read | Output Tokens | Tool Calls | Step Wall (s) |\n";
    ofs << "|---:|---:|---:|---:|---:|---:|---:|\n";
    for (const auto& kv : steps) {
        const auto& s = kv.second;
        const double sec = (s.t_end_ms > s.t_start_ms) ? double(s.t_end_ms - s.t_start_ms) / 1000.0 : 0.0;
        char row[256];
        std::snprintf(row, sizeof(row), "| %d | %d | %lld | %lld | %lld | %zu | %.1f |\n",
                      s.turn, s.step, (long long)s.input_tokens, (long long)s.cache_read_tokens,
                      (long long)s.output_tokens, s.calls.size(), sec);
        ofs << row;
    }
    ofs << "\n## Step-by-Step Replay\n\n";
    for (const auto& kv : steps) {
        const auto& s = kv.second;
        ofs << "### Turn " << s.turn << " Step " << s.step << " (`in=" << s.input_tokens << "`, `cache_read="
            << s.cache_read_tokens << "`, `out=" << s.output_tokens << "`)\n\n";
        if (!s.reasoning.empty()) {
            ofs << "<details>\n<summary>Reasoning (" << s.reasoning.size() << " chars)</summary>\n\n```text\n"
                << scrub_md_prose(clip_text(s.reasoning, 4000)) << "\n```\n\n</details>\n\n";
        }
        if (!s.text.empty()) {
            ofs << scrub_md_prose(s.text) << "\n\n";
        }
        for (const auto& tc : s.calls) {
            ofs << "**Tool Call:** `" << tc.name << "` (`" << tc.id << "`)\n\n```json\n"
                << scrub_md_prose(clip_text(tc.arguments, 2000)) << "\n```\n\n";
            if (!tc.result.empty()) {
                ofs << "<details>\n<summary>Tool Output (" << tc.result.size() << " chars)</summary>\n\n```text\n"
                    << scrub_md_prose(clip_text(tc.result, 2500)) << "\n```\n\n</details>\n\n";
            }
        }
    }
    ofs.close();

    if (!manifest_path.empty()) {
        std::ofstream mf(manifest_path, std::ios::trunc);
        if (!mf) {
            std::fprintf(stderr, "[ERROR] Cannot write manifest %s\n", manifest_path.c_str());
            return 1;
        }
        mf << "{\n"
           << "  \"schema\": \"bespoke-ontology.wave11-dhf-replay.v1\",\n"
           << "  \"release_tag\": \"" << release_tag << "\",\n"
           << "  \"total_lines\": " << total_lines << ",\n"
           << "  \"total_bytes\": " << total_bytes << ",\n"
           << "  \"turns_observed\": " << turns_started << ",\n"
           << "  \"turns_completed\": " << turns_completed << ",\n"
           << "  \"steps\": " << steps.size() << ",\n"
           << "  \"reasoning_blocks\": " << reasoning_blocks << ",\n"
           << "  \"reasoning_stream_events\": " << reasoning_stream_events << ",\n"
           << "  \"tool_calls\": " << tot_calls << ",\n"
           << "  \"peak_context_tokens\": " << peak_ctx << ",\n"
           << "  \"cumulative_tokens\": " << cum_toks << ",\n"
           << "  \"total_output_tokens\": " << tot_out << ",\n"
           << "  \"compactions\": " << compactions << "\n"
           << "}\n";
    }

    std::printf("[DSV41-SESSION-MD] Rendered %zu steps (%lld turns, %lld peak ctx, %lld output toks, %lld tool calls, compactions=%lld) -> %s\n",
                steps.size(), (long long)turns_completed, (long long)peak_ctx, (long long)tot_out,
                (long long)tot_calls, (long long)compactions, out_path.c_str());
    return 0;
}
