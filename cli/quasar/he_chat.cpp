#include "he_chat.h"
#include "json.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include <climits>
#include <cstdlib>
#include <cstring>

/* The rendered prompt is cut at the model's control markers, wherever the template itself wrote them; everything between two markers
 * is tokenized in one go, as it would be from the flat text, with markers in it left as plain text. */
static std::vector<uint32_t> encode(const he_vocab * v, const std::string & s, bool special) {
    std::vector<uint32_t> t(s.size() + 8); const int32_t k = s.empty() ? 0 : he_vocab_encode(v, s.data(), s.size(), special, t.data(), (int32_t) t.size());
    if (k < 0) throw std::runtime_error("tokenizer returned too many tokens");
    t.resize((size_t) k); return t;
}
static std::vector<uint32_t> tokens_of(const he_vocab * v, const std::vector<jinja::string_part> & parts) {
    std::vector<uint32_t> out; std::string plain;
    auto flush = [&] { const auto t = encode(v, plain, false); out.insert(out.end(), t.begin(), t.end()); plain.clear(); };
    for (const auto & p : parts) {
        if (p.is_input()) { plain += p.val; continue; }
        for (size_t i = 0; i < p.val.size();) { uint32_t id; const size_t n = he_vocab_marker_at(v, p.val.data() + i, p.val.size() - i, &id);
            if (n) { flush(); out.push_back(id); i += n; } else plain += p.val[i++]; }
    }
    flush(); return out;
}
static std::string piece(const he_vocab * v, int32_t id) { char b[256]; const int32_t n = id < 0 ? 0 : he_vocab_piece(v, (uint32_t) id, 1, b, sizeof b); return std::string(b, n > 0 ? (size_t) n : 0); }

extern "C" int32_t he_chat_encode(const he_vocab * v, const he_chat * c, uint32_t * out, int32_t cap, char ** text, char * err, size_t err_cap) {
    const char * at = "chat template";
    try {
        jinja::lexer lx; const auto lr = lx.tokenize(c->tmpl); const jinja::program prog = jinja::parse_from_tokens(lr);
        common_json msgs = common_json::array();
        if (c->messages) { at = "messages"; msgs = common_json::parse(c->messages); if (!msgs.is_array() || msgs.empty()) throw std::runtime_error("expected a list of messages");
            for (const auto & m : msgs) if (!m.is_object() || !m.contains("role") || !m.at("role").is_string()) throw std::runtime_error("every message needs a role"); }
        else { if (c->system) msgs.push_back(common_json{{"role", "system"}, {"content", c->system}}); msgs.push_back(common_json{{"role", "user"}, {"content", std::string(c->user, c->user_n)}}); }
        common_json in = common_json{{"messages", msgs}, {"add_generation_prompt", true}};
        if (c->effort) { in["reasoning_effort"] = c->effort; if (!strcmp(c->effort, "off")) in["enable_thinking"] = false; }
        if (c->vars) { at = "template variables"; const common_json x = common_json::parse(c->vars); if (!x.is_object()) throw std::runtime_error("expected an object such as {\"enable_thinking\": false}");
            for (const auto & [k, val] : x.items()) { if (k == "messages") throw std::runtime_error("messages cannot be set here"); in[k] = val; } }
        at = "chat template";
        jinja::context ctx(lr.source); jinja::global_from_json(ctx, in, 0);
        /* user text is marked; the usual role names are not, as some templates build their markers from them */
        const auto list = ctx.get_val("messages")->as_array();
        for (size_t i = 0; i < list.size(); i++) for (const auto & kv : list[i]->as_ordered_object()) {
            const std::string key = kv.first->as_string().str(), r = key == "role" ? kv.second->as_string().str() : "";
            if (r == "system" || r == "user" || r == "assistant" || r == "tool" || r == "developer") continue;
            jinja::value_mark_input(kv.second, jinja::MARK_INPUT); }
        ctx.set_val("bos_token", jinja::mk_val<jinja::value_string>(piece(v, he_vocab_bos(v)))); ctx.set_val("eos_token", jinja::mk_val<jinja::value_string>(piece(v, he_vocab_eos(v))));
        jinja::runtime rt(ctx); const auto parts = jinja::runtime::gather_string_parts(rt.execute(prog));
        const auto t = tokens_of(v, parts->as_string().parts);
        if (text) *text = strdup(parts->as_string().str().c_str());
        if ((int64_t) t.size() > cap) return -(int32_t) t.size();
        std::copy(t.begin(), t.end(), out); return (int32_t) t.size();
    } catch (const std::exception & e) { snprintf(err, err_cap, "%s: %s", at, e.what()); return INT32_MIN; }
}
