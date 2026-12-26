#include "answer.h"
#include <algorithm>
#include <cstring>
#include <sys/random.h>

namespace hexed {

std::string random_id(const char * prefix) {
    unsigned char b[12]; if (getrandom(b, sizeof b, 0) != (ssize_t) sizeof b) throw std::runtime_error("no random numbers");
    std::string s = prefix;
    for (unsigned char c : b) { s += "0123456789abcdef"[c >> 4]; s += "0123456789abcdef"[c & 15]; }
    return s;
}

static int64_t marker(const he_vocab * v, const char * text) { uint32_t id; return he_vocab_marker_at(v, text, strlen(text), &id) == strlen(text) ? (int64_t) id : -1; }
Markers::Markers(const he_vocab * v) {
    if (!v) return;
    think = marker(v, "<think>"); think_end = marker(v, "</think>"); call = marker(v, "<tool_call>"); call_end = marker(v, "</tool_call>");
    if (think < 0 || think_end < 0) think = think_end = -1;
    if (call < 0 || call_end < 0) call = call_end = -1;
}

Answer::Answer(const he_vocab * voc, const Markers & marks, const json & t, std::vector<std::string> s, const std::vector<uint32_t> & prompt) : v(voc), m(marks), tools(t), stop(std::move(s)) {
    for (size_t i = prompt.size(); i-- > 0;) { // the last reasoning marker of the prompt decides, if nothing but blanks follows it
        if (prompt[i] == m.think) { in = REASONING; break; }
        if (prompt[i] == m.think_end) break;
        char b[256]; const int32_t n = he_vocab_piece(v, prompt[i], 1, b, sizeof b);
        if (n < 0 || std::string(b, (size_t) n).find_first_not_of(" \r\n\t") != std::string::npos) break;
    }
}
Answer::Answer(const he_vocab * voc, std::vector<std::string> s) : v(voc), m(nullptr), stop(std::move(s)), plain(true) {}

// Bytes of s that end in the middle of a character. Bytes that can never become one count as whole.
static size_t unfinished(const std::string & s) {
    for (size_t k = 1; k <= 3 && k <= s.size(); k++) {
        const unsigned char c = (unsigned char) s[s.size() - k];
        if ((c & 0xC0) == 0x80) continue;
        const size_t need = c >= 0xF0 && c < 0xF5 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 1;
        return c < 0xF5 && need > k ? k : 0;
    }
    return 0;
}
// Replaces bytes that are not UTF-8, so that the JSON around them stays valid.
static std::string clean(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i]; const size_t n = c < 0x80 ? 1 : c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
        bool ok = n && i + n <= s.size();
        for (size_t k = 1; ok && k < n; k++) ok = ((unsigned char) s[i + k] & 0xC0) == 0x80;
        if (ok && n == 3) ok = !(c == 0xE0 && (unsigned char) s[i + 1] < 0xA0) && !(c == 0xED && (unsigned char) s[i + 1] >= 0xA0);
        if (ok && n == 4) ok = !(c == 0xF0 && (unsigned char) s[i + 1] < 0x90) && !(c == 0xF4 && (unsigned char) s[i + 1] >= 0x90);
        if (ok) { o.append(s, i, n); i += n; } else { o += "\xEF\xBF\xBD"; i++; }
    }
    return o;
}

// Gives out what is certain. Held back are blanks at the end, which are dropped if the part ends there, and beginnings of stop texts.
void Answer::release(Delta & d, bool all, bool drop_blanks) {
    std::string & out = in == REASONING ? d.reasoning : d.text; bool & any = in == REASONING ? any_reasoning : any_text;
    if (!plain && !any) held.erase(0, std::min(held.find_first_not_of("\r\n"), held.size())); // no blank lines in front
    size_t keep = 0;
    if (in == TEXT) {
        size_t first = std::string::npos;
        for (const auto & s : stop) first = std::min(first, held.find(s));
        if (first != std::string::npos) { held.resize(first); stop_hit = true; all = true; }
        else if (!all) for (const auto & s : stop) for (size_t k = std::min(s.size() - 1, held.size()); k > keep; k--) if (!held.compare(held.size() - k, k, s, 0, k)) { keep = k; break; }
    }
    if (!plain) {
        const size_t end = held.find_last_not_of(" \r\n\t"), blanks = held.size() - (end == std::string::npos ? 0 : end + 1);
        if (all && drop_blanks) { dropped = held.substr(held.size() - blanks); held.resize(held.size() - blanks); } else if (!all) keep = std::max(keep, blanks);
    }
    const size_t n = held.size() - keep;
    if (n) { out.append(held, 0, n); any = true; held.erase(0, n); }
}

void Answer::put(const std::string & piece, Delta & d) {
    bytes += piece; const size_t rest = unfinished(bytes);
    held += clean(bytes.substr(0, bytes.size() - rest)); bytes.erase(0, bytes.size() - rest);
    release(d, false, false);
}

Delta Answer::take(uint32_t token) {
    Delta d; if (stop_hit) return d;
    const auto leave = [&](bool drop) { held += clean(bytes); bytes.clear(); release(d, true, drop); held.clear(); };
    if (in == CALL) {
        if (token != m.call_end) { char b[512]; const int32_t n = he_vocab_piece(v, token, 1, b, sizeof b); if (n > 0) call.append(b, (size_t) n); return d; }
        ToolCall c; in = before_call;
        if (parse_tool_call(clean(call), tools, c)) { c.id = random_id("call_"); d.calls.push_back(c); calls++; }
        else put(dropped + "<tool_call>" + call + "</tool_call>", d); // not a call after all: the client gets it as it is
        call.clear(); return d;
    }
    if (token == m.think && in == TEXT && !any_text) { leave(true); in = REASONING; return d; }
    if (token == m.think_end && in == REASONING) { leave(true); in = TEXT; return d; }
    if (token == m.call && !tools.empty()) { leave(true); if (stop_hit) return d; before_call = TEXT; in = CALL; return d; }
    char b[512]; const bool shown = token == m.call || token == m.call_end; const int32_t n = he_vocab_piece(v, token, shown, b, sizeof b);
    if (n > 0) put(std::string(b, (size_t) n), d);
    return d;
}

Delta Answer::finish() {
    Delta d; if (stop_hit) return d;
    if (in == CALL) { in = before_call; held += dropped + "<tool_call>" + call; call.clear(); } // cut off in the middle of a call
    held += clean(bytes); bytes.clear(); release(d, true, !plain); held.clear();
    return d;
}

// ---- tool calls ----

static std::string stripped(const std::string & s) { const size_t a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }

// What the tool's description says about a parameter; an empty object if nothing.
static json schema_of(const json & tools, const std::string & name, const std::string & key) {
    for (const auto & t : tools) {
        const json f = t.is_object() && t.contains("function") ? t["function"] : t;
        if (!f.is_object() || !f.contains("name") || f["name"] != name || !f.contains("parameters") || !f["parameters"].is_object()) continue;
        const json & p = f["parameters"];
        if (p.contains("properties") && p["properties"].is_object() && p["properties"].contains(key) && p["properties"][key].is_object()) return p["properties"][key];
    }
    return json::object();
}
static void types_of(const json & s, std::vector<std::string> & out, int depth = 0) {
    if (depth > 4 || !s.is_object()) return;
    if (s.contains("type")) { if (s["type"].is_string()) out.push_back(s["type"].get<std::string>()); else if (s["type"].is_array()) for (const auto & x : s["type"]) if (x.is_string()) out.push_back(x.get<std::string>()); }
    for (const char * k : { "anyOf", "oneOf", "allOf" }) if (s.contains(k) && s[k].is_array()) for (const auto & x : s[k]) types_of(x, out, depth + 1);
    if (s.contains("enum") && s["enum"].is_array()) for (const auto & x : s["enum"]) if (x.is_string()) out.push_back("string");
}
// A value is written without quotes, so only the tool's description tells a text such as 12 from the number.
static json typed_value(const std::string & text, const json & schema) {
    std::vector<std::string> types; types_of(schema, types); const auto may = [&](const char * t) { return std::find(types.begin(), types.end(), t) != types.end(); };
    if (types.empty() || (may("string") && !(may("null") && text == "null"))) return text;
    const json j = json::parse(text, nullptr, false);
    if (j.is_discarded()) { if (may("boolean") && (text == "True" || text == "False")) return text == "True"; if (may("null") && text == "None") return nullptr; return text; }
    return j;
}

bool parse_tool_call(const std::string & whole, const json & tools, ToolCall & out) {
    const std::string s = stripped(whole);
    if (!s.empty() && s[0] == '{') {
        const json j = json::parse(s, nullptr, false);
        if (!j.is_object() || !j.contains("name") || !j["name"].is_string() || j["name"].get<std::string>().empty()) return false;
        json a = j.contains("arguments") ? j["arguments"] : j.contains("parameters") ? j["parameters"] : json::object();
        if (a.is_string()) a = json::parse(a.get<std::string>(), nullptr, false);
        if (!a.is_object()) return false;
        out.name = j["name"].get<std::string>(); out.arguments = a.dump(); return true;
    }
    static const std::string F = "<function=", E = "</function>", P = "<parameter=", Q = "</parameter>";
    if (s.compare(0, F.size(), F) || s.size() < E.size() || s.compare(s.size() - E.size(), E.size(), E)) return false;
    size_t at = s.find('>', F.size()); if (at == std::string::npos) return false;
    const std::string name = stripped(s.substr(F.size(), at - F.size())); if (name.empty() || name.find_first_of("\n<") != std::string::npos) return false;
    json args = json::object(); const size_t end = s.size() - E.size(); at++;
    const auto blanks = [&](size_t i) { while (i < end && strchr(" \r\n\t", s[i])) i++; return i; };
    while ((at = blanks(at)) < end) {
        if (s.compare(at, P.size(), P)) return false;
        const size_t k = s.find('>', at); if (k == std::string::npos || k >= end) return false;
        const std::string key = s.substr(at + P.size(), k - at - P.size());
        // The value ends at a </parameter> that is followed by the next parameter or the end; others belong to it.
        size_t q = k; for (;;) { q = s.find(Q, q + 1); if (q == std::string::npos || q >= end) return false; const size_t next = blanks(q + Q.size()); if (next == end || !s.compare(next, P.size(), P)) break; }
        std::string value = s.substr(k + 1, q - k - 1);
        if (!value.empty() && value[0] == '\n') value.erase(0, 1);
        if (!value.empty() && value.back() == '\n') value.pop_back();
        if (key.empty() || args.contains(key)) return false;
        args[key] = typed_value(value, schema_of(tools, name, key)); at = q + Q.size();
    }
    out.name = name; out.arguments = args.dump(-1, ' ', false, json::error_handler_t::replace); return true;
}

} // namespace hexed
