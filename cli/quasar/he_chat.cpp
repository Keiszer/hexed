#include "he_chat.h"
#include "json.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include <climits>
#include <cstdlib>
#include <cstring>

#include <memory>
#include <mutex>

/* The model's control markers, such as <|im_end|>: the tokens whose text the vocabulary only gives when asked for special ones. */
struct marker_list { std::vector<std::string> text; };
static std::shared_ptr<const marker_list> control_markers(const he_vocab * v) {
    static std::mutex lock; static std::map<std::pair<const he_vocab *, std::string>, std::shared_ptr<const marker_list>> known;
    /* a closed vocabulary's address can come back with another model, so its size, ends and template belong to the key */
    const char * t = he_vocab_chat_template(v); const std::string id = std::to_string(he_vocab_size(v)) + " " + std::to_string(he_vocab_bos(v)) + " " + std::to_string(he_vocab_eos(v)) + " " + (t ? t : "");
    const std::lock_guard<std::mutex> hold(lock); auto & at = known[{ v, id }]; if (at) return at;
    auto list = std::make_shared<marker_list>(); char b[256];
    for (int32_t i = 0; i < he_vocab_size(v); i++) { if (he_vocab_piece(v, (uint32_t) i, 0, b, sizeof b) != 0) continue; const int32_t n = he_vocab_piece(v, (uint32_t) i, 1, b, sizeof b); if (n > 1) list->text.emplace_back(b, (size_t) n); }
    return at = list;
}

/* Breaks up control markers in text from outside. A character that occurs nowhere in the request goes in after the first character of
 * every marker, of every marker's beginning at the end of a text, and before every marker's end at the start of one, in any case of letters.
 * So no filter, joining or change of case can make a marker of it. The character is taken out again before the text is tokenized. */
class breaker {
    std::shared_ptr<const marker_list> marks; std::vector<bool> used = std::vector<bool>(6400), first = std::vector<bool>(256); std::string raw, escaped;
    static char low(char c) { return c >= 'A' && c <= 'Z' ? (char) (c + 32) : c; }
    static bool same(const char * a, const char * b, size_t n) { for (size_t i = 0; i < n; i++) if (low(a[i]) != low(b[i])) return false; return true; }
    static size_t letter(const std::string & s, size_t i) { const unsigned char c = (unsigned char) s[i]; return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }
  public:
    explicit breaker(const he_vocab * v) : marks(control_markers(v)) { for (const auto & m : marks->text) first[(unsigned char) low(m[0])] = true; }
    /* notes the private-use characters a text holds, as they are or as \uXXXX */
    void look(const std::string & s) {
        for (size_t i = 0; i < s.size(); i++) {
            const unsigned char c = (unsigned char) s[i];
            if ((c == 0xEE || c == 0xEF) && i + 2 < s.size()) { const int u = ((c & 15) << 12) | ((s[i + 1] & 63) << 6) | (s[i + 2] & 63); if (u >= 0xE000 && u < 0xF900) used[(size_t) (u - 0xE000)] = true; }
            if (c == '\\' && i + 5 < s.size() && low(s[i + 1]) == 'u') { char * e; const std::string h = s.substr(i + 2, 4); const long u = strtol(h.c_str(), &e, 16); if (!*e && u >= 0xE000 && u < 0xF900) used[(size_t) (u - 0xE000)] = true; }
        }
    }
    void look(const common_json & j, int depth = 0) {
        if (depth > 64) throw std::runtime_error("nested more than 64 levels deep");
        if (j.is_string()) look(j.get<std::string>());
        else if (j.is_array()) for (const auto & x : j) look(x, depth + 1);
        else if (j.is_object()) for (const auto & [k, x] : j.items()) { look(k); look(x, depth + 1); }
    }
    void choose() {
        for (size_t i = 0; i < used.size(); i++) if (!used[i]) { const unsigned u = 0xE000u + (unsigned) i; char b[8]; raw = { (char) (0xE0 | (u >> 12)), (char) (0x80 | ((u >> 6) & 63)), (char) (0x80 | (u & 63)) }; snprintf(b, sizeof b, "\\u%04x", u); escaped = b; return; }
        throw std::runtime_error("the text uses every private character there is");
    }
    std::string broken(const std::string & s) const {
        std::string out; size_t done = 0;
        if (s.size() > 1) for (const auto & m : marks->text) { bool hit = false; for (size_t k = 1; k + 2 <= m.size() && !hit; k++) hit = m.size() - k <= s.size() && same(m.data() + k, s.data(), m.size() - k); if (hit) { out = raw; break; } }
        for (size_t i = 0; i < s.size(); i++) {
            if (!first[(unsigned char) low(s[i])]) continue;
            for (const auto & m : marks->text) if (same(m.data(), s.data() + i, std::min(m.size(), s.size() - i))) { const size_t n = std::min(letter(s, i), s.size() - i); out.append(s, done, i + n - done); out += raw; done = i + n; break; }
        }
        return out.append(s, done, std::string::npos);
    }
    common_json broken(const common_json & j) const {
        if (j.is_string()) return common_json(broken(j.get<std::string>()));
        if (j.is_array()) { common_json a = common_json::array(); for (const auto & x : j) a.push_back(broken(x)); return a; }
        if (j.is_object()) { common_json o = common_json::object(); for (const auto & [k, x] : j.items()) o[broken(k)] = broken(x); return o; }
        return j;
    }
    std::string whole(std::string s) const {
        for (const std::string & x : { raw, escaped }) { size_t at = s.find(x), last = 0; if (at == std::string::npos) continue; std::string o; for (; at != std::string::npos; at = s.find(x, last)) { o.append(s, last, at - last); last = at + x.size(); } s = o.append(s, last, std::string::npos); }
        return s;
    }
};

/* The rendered prompt is cut at the model's control markers, wherever the template itself wrote them; everything between two markers
 * is tokenized in one go, as it would be from the flat text, with markers in it left as plain text. */
static std::vector<uint32_t> encode(const he_vocab * v, const std::string & s, bool special) {
    std::vector<uint32_t> t(s.size() + 8); const int32_t k = s.empty() ? 0 : he_vocab_encode(v, s.data(), s.size(), special ? 3 : 2, t.data(), (int32_t) t.size());
    if (k < 0) throw std::runtime_error("tokenizer returned too many tokens");
    t.resize((size_t) k); return t;
}
static std::vector<uint32_t> tokens_of(const he_vocab * v, const std::vector<jinja::string_part> & parts, const breaker & brk) {
    std::vector<uint32_t> out; std::string plain;
    auto flush = [&] { const auto t = encode(v, brk.whole(plain), false); out.insert(out.end(), t.begin(), t.end()); plain.clear(); };
    for (const auto & p : parts) {
        if (p.is_input()) { plain += p.val; continue; }
        for (size_t i = 0; i < p.val.size();) { uint32_t id; const size_t n = he_vocab_marker_at(v, p.val.data() + i, p.val.size() - i, &id);
            if (n) { flush(); out.push_back(id); i += n; } else plain += p.val[i++]; }
    }
    flush(); return out;
}
static std::string piece(const he_vocab * v, int32_t id) { char b[256]; const int32_t n = id < 0 ? 0 : he_vocab_piece(v, (uint32_t) id, 1, b, sizeof b); return std::string(b, n > 0 ? (size_t) n : 0); }

/* the usual role names are not marked as text from outside, as some templates build their markers from them */
static bool usual_role(const std::string & r) { return r == "system" || r == "user" || r == "assistant" || r == "tool" || r == "developer"; }

extern "C" int32_t he_chat_encode(const he_vocab * v, const he_chat * c, uint32_t * out, int32_t cap, char ** text, char * err, size_t err_cap) {
    const char * at = "chat template"; struct limits { limits() { jinja::work_limit::start((int64_t) 1 << 29, 10); } ~limits() { jinja::work_limit::stop(); } } const limited;
    try {
        if (strlen(c->tmpl) > 1u << 20) throw std::runtime_error("larger than 1 MB");
        jinja::lexer lx; const auto lr = lx.tokenize(c->tmpl); const jinja::program prog = jinja::parse_from_tokens(lr);
        breaker brk(v); brk.look(std::string(c->tmpl)); common_json msgs = common_json::array(), tools = common_json::array(), vars = common_json::object();
        if (c->messages) { at = "messages"; msgs = common_json::parse(c->messages); if (!msgs.is_array() || msgs.empty()) throw std::runtime_error("expected a list of messages");
            for (const auto & m : msgs) if (!m.is_object() || !m.contains("role") || !m.at("role").is_string()) throw std::runtime_error("every message needs a role"); }
        else { if (c->system) msgs.push_back(common_json{{"role", "system"}, {"content", c->system}}); msgs.push_back(common_json{{"role", "user"}, {"content", std::string(c->user, c->user_n)}}); }
        brk.look(msgs);
        if (c->tools) { at = "tools"; tools = common_json::parse(c->tools); if (!tools.is_array()) throw std::runtime_error("expected a list of tools"); brk.look(tools); }
        if (c->vars) { at = "template variables"; vars = common_json::parse(c->vars); if (!vars.is_object()) throw std::runtime_error("expected an object such as {\"enable_thinking\": false}");
            for (const auto & [k, val] : vars.items()) { (void) val; if (k == "messages" || (k == "tools" && c->tools)) throw std::runtime_error(k + " cannot be set here"); } brk.look(vars); }
        if (c->effort) brk.look(std::string(c->effort));
        at = "chat template"; brk.choose();
        common_json in = common_json{{"messages", brk.broken(msgs)}, {"add_generation_prompt", true}}; if (c->tools && !tools.empty()) in["tools"] = brk.broken(tools);
        if (c->effort) { in["reasoning_effort"] = brk.broken(std::string(c->effort)); in["enable_thinking"] = strcmp(c->effort, "off") != 0; }
        const common_json own = brk.broken(vars); for (const auto & [k, val] : own.items()) in[k] = val;
        jinja::context ctx(lr.source); jinja::global_from_json(ctx, in, 0);
        /* a second protection beside the broken markers: text from outside is marked, and marked text is never searched for markers */
        if (in.contains("tools")) jinja::value_mark_input(ctx.get_val("tools"), jinja::MARK_INPUT);
        for (const auto & [k, val] : own.items()) { (void) val; jinja::value_mark_input(ctx.get_val(k), jinja::MARK_INPUT); }
        const auto list = ctx.get_val("messages")->as_array();
        for (size_t i = 0; i < list.size(); i++) for (const auto & kv : list[i]->as_ordered_object())
            if (kv.first->as_string().str() != "role" || !usual_role(kv.second->as_string().str())) jinja::value_mark_input(kv.second, jinja::MARK_INPUT);
        ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(piece(v, he_vocab_bos(v)))); ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(piece(v, he_vocab_eos(v))));
        jinja::runtime rt(ctx); const auto parts = jinja::runtime::gather_string_parts(rt.execute(prog));
        auto t = tokens_of(v, parts->as_string().parts, brk);
        { uint32_t two[8]; const int32_t bos = he_vocab_bos(v); if (bos >= 0 && he_vocab_encode(v, "a", 1, 0, two, 8) > 1 && two[0] == (uint32_t) bos && (t.empty() || t[0] != two[0])) t.insert(t.begin(), two[0]); } /* a model whose texts begin with a token, and a template that leaves it to the tokenizer */
        if (text) *text = strdup(brk.whole(parts->as_string().str()).c_str());
        if ((int64_t) t.size() > cap) return -(int32_t) t.size();
        std::copy(t.begin(), t.end(), out); return (int32_t) t.size();
    } catch (const std::exception & e) { snprintf(err, err_cap, "%s: %s", at, e.what()); return INT32_MIN; }
}
