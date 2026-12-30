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
    const auto pair = [&](const char * a, const char * b, int64_t & x, int64_t & y) { x = marker(v, a); y = marker(v, b); if (x < 0 || y < 0) x = y = -1; return x >= 0; };
    if (!pair("<think>", "</think>", think, think_end) && !pair("[THINK]", "[/THINK]", think, think_end)) named = pair("<|channel>", "<channel|>", think, think_end);
    for (const auto & [a, b] : std::vector<std::pair<const char *, const char *>>{ { "<tool_call>", "</tool_call>" }, { "<|tool_call>", "<tool_call|>" }, { "<|tool_call_start|>", "<|tool_call_end|>" } }) if (pair(a, b, call, call_end)) { call_text = a; call_end_text = b; break; }
    if (call < 0 && marker(v, "[ARGS]") >= 0 && (call = marker(v, "[TOOL_CALLS]")) >= 0) call_text = "[TOOL_CALLS]"; // [TOOL_CALLS]name[ARGS]{...}: no end mark, the next call or the end of the answer ends it
    start = marker(v, "<|start|>"); message = marker(v, "<|message|>"); eom = marker(v, "<|eom|>"); if (start < 0 || message < 0 || eom < 0) start = message = eom = -1;
}
static std::string stripped(const std::string & s) { const size_t a = s.find_first_not_of(" \r\n\t"), b = s.find_last_not_of(" \r\n\t"); return a == std::string::npos ? "" : s.substr(a, b - a + 1); }

Answer::Answer(const he_vocab * voc, const Markers & marks, const json & t, std::vector<std::string> s, const std::vector<uint32_t> & prompt) : v(voc), m(marks), tools(t), stop(std::move(s)) {
    bare = !tools.empty() && m.call < 0 && m.start < 0;
    if (m.start >= 0) { for (size_t i = prompt.size(); i-- > 0;) { if (prompt[i] == m.start) in = HEADER; if (prompt[i] == m.start || prompt[i] == m.message || prompt[i] == m.eom) break; } return; } // the prompt ends in the middle of a message's header
    static const std::string NAME = "thought"; std::string tail;
    for (size_t i = prompt.size(); i-- > 0;) { // the last reasoning marker of the prompt decides, if nothing but blanks (and the reasoning's name) follows it
        if (prompt[i] == m.think) { in = REASONING; label = m.named && stripped(tail) != NAME; break; }
        if (prompt[i] == m.think_end) break;
        char b[256]; const int32_t n = he_vocab_piece(v, prompt[i], 1, b, sizeof b); if (n < 0) break;
        tail.insert(0, b, (size_t) n); const std::string so = stripped(tail);
        if (!so.empty() && !(m.named && so.size() <= NAME.size() && !NAME.compare(NAME.size() - so.size(), so.size(), so))) break;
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
    if (label && in == REASONING) { const size_t e = held.find('\n'); if (e == std::string::npos) { if (all) held.clear(); return; } held.erase(0, e + 1); label = false; }
    if (bare && in == TEXT && !any_text) {
        const size_t a = held.find_first_not_of(" \r\n\t"); if (a == std::string::npos && !all) return;
        if (a != std::string::npos && held[a] == '{' && !all) { call = held; held.clear(); before_call = TEXT; in = CALL; bare_call = true; return; }
        bare = false;
    }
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

void Answer::leave(Delta & d, bool drop) { held += clean(bytes); bytes.clear(); release(d, true, drop); held.clear(); label = false; }

// The call is complete. What is none after all, the client gets as it is.
void Answer::end_call(Delta & d) {
    std::vector<ToolCall> list; const std::string text = clean(call + bytes); bytes.clear(); in = before_call;
    bool ok = parse_tool_calls(text, tools, list);
    if (ok && bare_call) for (const auto & c : list) ok = ok && std::any_of(tools.begin(), tools.end(), [&](const json & t) { const json f = t.is_object() && t.contains("function") ? t["function"] : t; return f.is_object() && f.contains("name") && f["name"] == c.name; }); // without a marker it has to be a tool there is
    if (ok) for (auto & c : list) { c.id = random_id("call_"); d.calls.push_back(c); calls++; }
    else { const bool marks = m.call >= 0 && !bare_call; bare = false; held += dropped + (marks ? m.call_text : "") + text + (marks ? m.call_end_text : ""); release(d, false, false); }
    bare_call = false; call.clear(); dropped.clear();
}

// The header of a message is complete: to=self is reasoning, to=NAME calls that tool, all others are for the user.
void Answer::addressed() {
    std::string to; const size_t a = header.find("to="); if (a != std::string::npos) to = header.substr(a + 3, header.find_first_of(" \r\n\t", a) == std::string::npos ? std::string::npos : header.find_first_of(" \r\n\t", a) - a - 3);
    header.clear(); if (to == "self") { in = REASONING; if (any_reasoning) held = "\n\n"; return; }
    if (to.empty() || to == "user" || to == "commentary" || tools.empty()) { in = TEXT; if (any_text) held = "\n\n"; return; }
    before_call = TEXT; in = CALL;
}

Delta Answer::take(uint32_t token) {
    Delta d; if (stop_hit) return d;
    char b[512]; const auto piece = [&](bool special) { const int32_t n = he_vocab_piece(v, token, special, b, sizeof b); return std::string(b, n > 0 ? (size_t) n : 0); };
    if (!plain && m.start >= 0) {
        if (token == m.start || token == m.eom) { if (in == CALL) end_call(d); if (in != HEADER) leave(d, true); in = HEADER; header.clear(); return d; }
        if (in == HEADER) { if (token == m.message) addressed(); else header += piece(false); return d; }
    }
    if (in == CALL) { if (m.call_end < 0 && token == m.call && !bare_call) { end_call(d); leave(d, true); if (!stop_hit) in = CALL; } else if (token == m.call_end) end_call(d); else call += piece(true); return d; }
    if (token == m.think && in == TEXT && !any_text) { leave(d, true); in = REASONING; label = m.named; return d; }
    if (token == m.think_end && in == REASONING) { leave(d, true); in = TEXT; return d; }
    if (token == m.call && !tools.empty()) { leave(d, true); if (stop_hit) return d; before_call = TEXT; in = CALL; return d; }
    const std::string p = piece(token == m.call || token == m.call_end);
    if (!p.empty()) put(p, d);
    return d;
}

Delta Answer::finish() {
    Delta d; if (stop_hit) return d;
    if (in == CALL && (bare_call || m.call_end < 0)) end_call(d); // nothing marks the end of such a call but the end of the answer
    if (in == CALL) { in = before_call; held += dropped + m.call_text + call; call.clear(); } // cut off in the middle of a call
    held += clean(bytes); bytes.clear(); release(d, true, !plain); held.clear();
    return d;
}

// ---- tool calls ----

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


// Values as models write them in calls: JSON, Python, and texts between <|"|>.
namespace {
struct Values {
    const std::string & s; size_t i = 0;
    void blanks() { while (i < s.size() && strchr(" \r\n\t", s[i])) i++; }
    bool eat(const char * t) { blanks(); const size_t n = strlen(t); if (s.compare(i, n, t)) return false; i += n; return true; }
    static bool in_name(char c) { return isalnum((unsigned char) c) || strchr("_.-:", c); }
    std::string name() { blanks(); const size_t a = i; while (i < s.size() && s[i] && in_name(s[i])) i++; return s.substr(a, i - a); }
    // Is the quote before place k the end of a text? Some templates write texts without escapes, so a quote inside one is told by what follows. argument: of name(key='text', ...)
    bool ends(size_t k, bool argument) const {
        while (k < s.size() && strchr(" \r\n\t", s[k])) k++;
        if (k >= s.size()) return true;
        if (!argument) return strchr(",:)]}", s[k]) != nullptr;
        const char c = s[k++]; while (k < s.size() && strchr(" \r\n\t", s[k])) k++;
        if (c == ')') return k >= s.size() || s[k] == ',' || s[k] == ']';
        if (c != ',') return false;
        const size_t a = k; while (k < s.size() && s[k] && in_name(s[k])) k++;
        return k == a ? k < s.size() && s[k] == ')' : k < s.size() && s[k] == '=';
    }
    bool text(json & out, bool argument) {
        static const std::string Q = "<|\"|>";
        if (!s.compare(i, Q.size(), Q)) { const size_t e = s.find(Q, i + Q.size()); if (e == std::string::npos) return false; out = s.substr(i + Q.size(), e - i - Q.size()); i = e + Q.size(); return true; }
        const char q = s[i]; std::string t;
        for (size_t k = i + 1; k < s.size(); k++) {
            if (s[k] == q && ends(k + 1, argument)) { out = t; i = k + 1; return true; }
            if (s[k] != '\\' || k + 1 == s.size()) { t += s[k]; continue; }
            const char c = s[++k]; const char * const at = strchr("nrt\\'\"/", c);
            if (c == 'u' && k + 4 < s.size()) { const json u = json::parse("\"" + s.substr(k - 1, k + 9 < s.size() && !s.compare(k + 5, 2, "\\u") ? 12 : 6) + "\"", nullptr, false); if (u.is_string()) { t += u.get<std::string>(); k += !s.compare(k + 5, 2, "\\u") ? 10 : 4; continue; } }
            if (at && c) t += "\n\r\t\\'\"/"[at - "nrt\\'\"/"]; else { t += '\\'; t += c; }
        }
        return false;
    }
    bool value(json & out, bool argument = false, int deep = 0) {
        blanks(); if (i >= s.size() || deep > 60) return false;
        if (s[i] == '"' || s[i] == '\'' || !s.compare(i, 5, "<|\"|>")) return text(out, argument);
        if (s[i] == '{') { i++; out = json::object(); if (eat("}")) return true;
            do { json k, x; blanks(); if (i < s.size() && (s[i] == '"' || s[i] == '\'' || s[i] == '<')) { if (!text(k, false)) return false; } else { const size_t e = s.find(':', i); if (e == std::string::npos) return false; k = stripped(s.substr(i, e - i)); i = e; }
                if (!eat(":") || !value(x, false, deep + 1)) return false; out[k.get<std::string>()] = x; } while (eat(","));
            return eat("}"); }
        if (s[i] == '[') { i++; out = json::array(); if (eat("]")) return true; do { json x; if (!value(x, false, deep + 1)) return false; out.push_back(x); } while (eat(",")); return eat("]"); }
        const size_t a = i; while (i < s.size() && !strchr(",)]}", s[i])) i++;
        const std::string w = stripped(s.substr(a, i - a)); if (w.empty()) return false;
        if (w == "True" || w == "False") { out = w == "True"; return true; } if (w == "None") { out = nullptr; return true; }
        out = json::parse(w, nullptr, false); if (out.is_discarded()) out = w;
        return true;
    }
};
std::string dumped(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }
} // namespace

bool parse_tool_calls(const std::string & whole, const json & tools, std::vector<ToolCall> & out) {
    out.clear(); ToolCall one; if (parse_tool_call(whole, tools, one)) { out.push_back(one); return true; }
    const std::string s = stripped(whole); Values r{ s };
    if (!s.compare(0, 5, "call:")) { // call:name{key:value,...}
        while (r.eat("call:")) { ToolCall c; json a; const size_t e = s.find('{', r.i); if (e == std::string::npos) return false; c.name = stripped(s.substr(r.i, e - r.i)); r.i = e; if (c.name.empty() || !r.value(a) || !a.is_object()) return false; c.arguments = dumped(a); out.push_back(c); (void) r.eat(","); }
        r.blanks(); return r.i == s.size(); }
    if (const size_t e = s.find("[ARGS]"); e != std::string::npos && s[0] != '{') { // name[ARGS]{...}, in some models name[CALL_ID]id[ARGS]{...}
        const size_t n = std::min(e, s.find("[CALL_ID]")); ToolCall c; c.name = stripped(s.substr(0, n)); const json a = json::parse(s.substr(e + 6), nullptr, false); if (c.name.empty() || c.name.find_first_of(" \r\n\t[](){}<>\"") != std::string::npos || !a.is_object()) return false;
        c.arguments = dumped(a); out.push_back(c); return true; }
    if (!s.empty() && s[0] == '[') { // [name(key=value, ...), ...]
        r.i = 1; do { ToolCall c; json a = json::object(); c.name = r.name(); if (c.name.empty() || !r.eat("(")) return false;
            if (!r.eat(")")) { do { const std::string k = r.name(); json x; if (k.empty() || a.contains(k) || !r.eat("=") || !r.value(x, true)) return false; a[k] = x; } while (r.eat(",")); if (!r.eat(")")) return false; }
            c.arguments = dumped(a); out.push_back(c); } while (r.eat(","));
        return r.eat("]") && r.i == s.size(); }
    // <x:invoke name="..."> with any x
    size_t at = s.find(":invoke name=\""); if (at == std::string::npos) return false; const size_t lt = s.rfind('<', at); if (lt == std::string::npos) return false; const std::string x = s.substr(lt + 1, at - lt - 1), I = "<" + x + ":invoke name=\"", E = "</" + x + ":invoke>", P = "<" + x + ":parameter name=\"", Q = "</" + x + ":parameter>";
    for (at = s.find(I); at != std::string::npos; at = s.find(I, at)) {
        ToolCall c; json a = json::object(); at += I.size(); size_t e = s.find("\">", at); if (e == std::string::npos) return false; c.name = s.substr(at, e - at); if (c.name.empty()) return false; at = e + 2;
        for (;;) { while (at < s.size() && strchr(" \r\n\t", s[at])) at++;
            if (!s.compare(at, E.size(), E)) { at += E.size(); break; }
            if (s.compare(at, P.size(), P)) return false;
            at += P.size(); e = s.find("\">", at); if (e == std::string::npos) return false; const std::string k = s.substr(at, e - at); at = e + 2;
            // the value ends where the next parameter or the end of the call follows
            size_t q = at; for (;; q++) { q = s.find(Q, q); if (q == std::string::npos) return false; size_t n = q + Q.size(); while (n < s.size() && strchr(" \r\n\t", s[n])) n++; if (!s.compare(n, P.size(), P) || !s.compare(n, E.size(), E)) break; }
            if (k.empty() || a.contains(k)) return false;
            a[k] = typed_value(s.substr(at, q - at), schema_of(tools, c.name, k)); at = q + Q.size(); }
        c.arguments = dumped(a); out.push_back(c); }
    return !out.empty();
}

} // namespace hexed
