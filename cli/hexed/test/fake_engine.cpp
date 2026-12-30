// fake_engine --model GGUF --ctx-size N --conversations N: an engine without a DSP, for testing the server. It speaks engine_protocol.h and does what
// the prompt tells it: the last SAY{...} in the prompt is a JSON object with text (what to answer), delay_ms (per token), read_ms (per 1,000 prompt
// tokens), die_after, hang_after, fail_after (tokens), repeat. Without one it says how many tokens it got. HEXED_FAKE: load_ms, load_fail, load_die (JSON).
#include "../engine_protocol.h"
#include "../../quasar/he_vocab.h"
extern "C" {
#include "../../model_info.h"
}
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <poll.h>
#include <thread>
using json = nlohmann::json; using Clock = std::chrono::steady_clock;
static int fd = 3; static uint64_t cancelled = 0; static std::vector<std::vector<uint32_t>> slots;
static void nap(double ms) { std::this_thread::sleep_for(std::chrono::microseconds((int64_t) (ms * 1000))); }
struct Message { hx_head h; std::vector<uint32_t> w; };
static bool get(Message & m, int wait) { pollfd p = { fd, POLLIN, 0 }; if (poll(&p, 1, wait) <= 0) return false; if (hx_read(fd, &m.h, sizeof m.h)) _exit(0); m.w.assign((m.h.bytes + 3) / 4, 0); if (m.h.bytes && hx_read(fd, m.w.data(), m.h.bytes)) _exit(0); if (m.h.type == HX_QUIT) _exit(0); return true; }
int main(int c, char ** v) {
    std::string model; uint32_t ctx = 4096, n = 2; for (int i = 1; i + 1 < c; i++) { const std::string a = v[i]; if (a == "--model") model = v[i + 1]; if (a == "--ctx-size") ctx = (uint32_t) atoi(v[i + 1]); if (a == "--conversations") n = (uint32_t) atoi(v[i + 1]); }
    for (int i = 1; i < c; i++) if (!strcmp(v[i], "--check")) { // as the universal loader in hexed-engine: anything with layers runs here
        static model_info m; char e[4400]; const json q = json::parse(getenv("HEXED_FAKE") ? getenv("HEXED_FAKE") : "{}"); if (q.contains("check")) puts(q["check"].get<std::string>().c_str()); else if (mi_read(model.c_str(), &m, e, sizeof e)) printf("NO: %s\n", e); else puts(m.layers ? "runs" : "NO: it has no decoder layers"); return 0; }
    if (const char * f = getenv("HEXED_ENGINE_FD")) fd = atoi(f);
    const json o = json::parse(getenv("HEXED_FAKE") ? getenv("HEXED_FAKE") : "{}"); printf("fake engine, key in the environment: %s\n", getenv("HEXED_API_KEY") ? "YES" : "no"); fflush(stdout);
    const double load = o.value("load_ms", 0.0); for (uint32_t i = 0; i < 10; i++) { const hx_loading l = { i, 10 }; hx_send(fd, HX_LOADING, 0, &l, sizeof l, nullptr, 0); nap(load / 10); }
    if (o.contains("load_note")) { const std::string t = o["load_note"]; hx_send(fd, HX_NOTE, 0, t.data(), t.size(), nullptr, 0); } if (const char * f = getenv("HEXED_FAKE_ARGS")) if (FILE * w = fopen(f, "w")) { for (int i = 1; i < c; i++) fprintf(w, "%s\n", v[i]); fclose(w); }
    if (o.contains("refuse")) for (int i = 1; i < c; i++) if (o["refuse"] == v[i]) { const std::string t = "not enough free memory"; hx_send(fd, HX_FAILED, 0, t.data(), t.size(), nullptr, 0); return 2; }
    if (o.contains("load_fail")) { const std::string t = o["load_fail"]; hx_send(fd, HX_FAILED, 0, t.data(), t.size(), nullptr, 0); return 2; } if (o.contains("load_die")) abort();
    char err[300]; he_vocab * voc = he_vocab_open(model.c_str(), err, sizeof err); if (!voc) { hx_send(fd, HX_FAILED, 0, err, strlen(err), nullptr, 0); return 2; }
    slots.resize(n); const hx_ready r = { HX_VERSION, (uint32_t) he_vocab_size(voc), ctx, n, 512, o.value("aside", 0u) }; hx_send(fd, HX_READY, 0, &r, sizeof r, nullptr, 0);
    for (Message m;;) {
        if (!get(m, -1)) continue;
        if (m.h.type == HX_FORGET) { slots[m.w[0]].clear(); printf("forget %u\n", m.w[0]); fflush(stdout); continue; }
        if (m.h.type != HX_GENERATE) continue;
        hx_generate g; memcpy(&g, m.w.data(), sizeof g); const std::vector<uint32_t> p(m.w.begin() + sizeof g / 4, m.w.end()); const uint64_t id = m.h.request; hx_done d = { HX_END, g.tokens, 0, 0, 0, 0 }; Message x;
        std::string text; char b[512]; for (uint32_t t : p) { const int32_t k = he_vocab_piece(voc, t, 1, b, sizeof b); text.append(b, k > 0 ? (size_t) k : 0); }
        json s = json::object(); const size_t at = text.rfind("SAY{"); if (at != std::string::npos) { int deep = 0; size_t e = at + 3; bool q = false; for (; e < text.size(); e++) { if (text[e] == '\\') { e++; continue; } if (text[e] == '"') q = !q; if (!q && text[e] == '{') deep++; if (!q && text[e] == '}' && !--deep) break; } s = json::parse(text.substr(at + 3, e - at - 2), nullptr, false); if (!s.is_object()) s = { { "text", "bad script" } }; }
        if (at != std::string::npos && text.find("<|im_start|>tool", at) != std::string::npos) s = { { "text", "</think>done" } }; // the command has been run; asking for it again would never end
        std::string say = s.value("text", "I got " + std::to_string(g.tokens) + " tokens, slot " + std::to_string(g.slot) + ", temp " + std::to_string(g.temp).substr(0, 4) + ", top_k " + std::to_string(g.top_k) + ", seed " + std::to_string(g.seed) + ", most " + std::to_string(g.most)); const int again = s.value("repeat", 1); std::string all; for (int i = 0; i < again; i++) all += say;
        std::vector<uint32_t> out(all.size() + 8); out.resize((size_t) he_vocab_encode(voc, all.data(), all.size(), 3, out.data(), (int32_t) out.size()));
        const auto stop = [&] { while (get(x, 0)) if (x.h.type == HX_CANCEL) cancelled = x.h.request; return cancelled == id; };
        auto & slot = slots[g.slot]; d.reused = (uint32_t) (std::mismatch(slot.begin(), slot.begin() + (std::ptrdiff_t) std::min(slot.size(), p.size()), p.begin()).first - slot.begin()); if (d.reused == g.tokens) d.reused--; auto t0 = Clock::now(); bool end = false;
        for (uint32_t i = d.reused; i < g.tokens && !end; i += 512) { nap(s.value("read_ms", 0.0) * 0.512); const hx_reading y = { d.reused, std::min(i + 512, g.tokens), g.tokens, 0 }; hx_send(fd, HX_READING, id, &y, sizeof y, nullptr, 0); end = stop(); }
        d.read_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); t0 = Clock::now(); slot = p; std::string why;
        for (uint32_t t : out) { if (end) break; if (d.made >= g.most) { d.why = HX_LENGTH; break; } if ((int) d.made == s.value("die_after", -1)) abort(); if ((int) d.made == s.value("hang_after", -1)) for (;;) nap(1000); if ((int) d.made == s.value("fail_after", -1)) { d.why = HX_ERROR; why = "scripted failure at /secret/path"; break; }
            nap(s.value("delay_ms", 0.0)); hx_send(fd, HX_TOKENS, id, &t, 4, nullptr, 0); { const hx_busy u = { 960000, 1000000 }; hx_send(fd, HX_BUSY, id, &u, sizeof u, nullptr, 0); } slot.push_back(t); d.made++; end = stop(); }
        if (end) d.why = HX_CANCELLED;
        d.answer_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); hx_send(fd, HX_DONE, id, &d, sizeof d, why.data(), why.size());
    }
}
