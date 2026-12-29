/* Contains code adapted from ggml / ggml-hexagon (llama.cpp): MIT, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_NOTICES.md. */ #include "he_vocab.h"
#include "llama-model-loader.h"
#include "llama-vocab.h"
#include <cstdarg>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <memory>

void he_vocab_log(bool important, const char * fmt, ...) {
    if (!important && !getenv("HOST_ENGINE_VERBOSE")) return;
    va_list a; va_start(a, fmt); vfprintf(stderr, fmt, a); va_end(a);
}
std::string format(const char * fmt, ...) {
    va_list a, b; va_start(a, fmt); va_copy(b, a);
    const int n = vsnprintf(nullptr, 0, fmt, a); std::string s((size_t) (n < 0 ? 0 : n) + 1, 0);
    vsnprintf(&s[0], s.size(), fmt, b); s.pop_back(); va_end(a); va_end(b); return s;
}
/* from llama.cpp src/llama-impl.cpp */
void replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list a; va_start(a, fmt); fprintf(stderr, "%s:%d: ", file, line); vfprintf(stderr, fmt, a); fputc('\n', stderr); va_end(a); abort();
}

/* ---- GGUF metadata, every read checked against the file ---- */
struct kv_item { gguf_type type = GGUF_TYPE_UINT8, sub = GGUF_TYPE_UINT8; std::string raw; std::vector<std::string> strs; size_t n = 1; };
struct gguf_context { std::vector<kv_item> kv; std::unordered_map<std::string, int64_t> idx; };
static size_t width(uint32_t t) {
    static const size_t w[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
    return t < sizeof w / sizeof *w ? w[t] : 0;
}
namespace { struct file_reader {
    FILE * f; uint64_t left;
    void get(void * p, uint64_t n) { if (n > left || fread(p, 1, n, f) != n) throw std::runtime_error("model file is cut short"); left -= n; }
    template <typename T> T num() { T v; get(&v, sizeof v); return v; }
    std::string str() { const uint64_t n = num<uint64_t>(); if (n > left) throw std::runtime_error("bad string length in model file"); std::string s(n, 0); get(&s[0], n); return s; }
}; }
static void read_meta(const char * path, gguf_context & c) {
    std::unique_ptr<FILE, int (*)(FILE *)> f(fopen(path, "rb"), fclose);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    if (fseek(f.get(), 0, SEEK_END)) throw std::runtime_error("cannot read model file");
    file_reader r{f.get(), (uint64_t) ftell(f.get())}; rewind(f.get());
    char magic[4]; r.get(magic, 4); if (memcmp(magic, "GGUF", 4)) throw std::runtime_error("not a GGUF file");
    const uint32_t ver = r.num<uint32_t>(); if (ver != 2 && ver != 3) throw std::runtime_error("unsupported GGUF version");
    r.num<uint64_t>(); const uint64_t n = r.num<uint64_t>(); if (n > 100000) throw std::runtime_error("bad metadata count");
    for (uint64_t i = 0; i < n; i++) {
        const std::string key = r.str(); kv_item it; uint32_t t = r.num<uint32_t>(); it.type = (gguf_type) t;
        if (t == GGUF_TYPE_ARRAY) { t = r.num<uint32_t>(); it.sub = (gguf_type) t; const uint64_t m = r.num<uint64_t>(); if (m > r.left) throw std::runtime_error("bad array length in model file"); it.n = m; }
        if (t == GGUF_TYPE_STRING) { it.strs.reserve(it.n); for (size_t k = 0; k < it.n; k++) it.strs.push_back(r.str()); }
        else { const size_t w = width(t); if (!w) throw std::runtime_error("unknown metadata type for " + key); if (it.n > r.left / w) throw std::runtime_error("bad array length in model file"); it.raw.resize(it.n * w); if (it.n) r.get(&it.raw[0], it.raw.size()); }
        if (!c.idx.emplace(key, (int64_t) c.kv.size()).second) throw std::runtime_error("duplicate metadata key " + key);
        c.kv.push_back(std::move(it));
    }
}
int64_t gguf_find_key(const gguf_context * c, const char * key) { auto i = c->idx.find(key); return i == c->idx.end() ? -1 : i->second; }
gguf_type gguf_get_kv_type(const gguf_context * c, int64_t i) { return c->kv.at(i).type; }
gguf_type gguf_get_arr_type(const gguf_context * c, int64_t i) { GGML_ASSERT(c->kv.at(i).type == GGUF_TYPE_ARRAY); return c->kv[i].sub; }
size_t gguf_get_arr_n(const gguf_context * c, int64_t i) { GGML_ASSERT(c->kv.at(i).type == GGUF_TYPE_ARRAY); return c->kv[i].n; }
const void * gguf_get_arr_data(const gguf_context * c, int64_t i) { GGML_ASSERT(c->kv.at(i).type == GGUF_TYPE_ARRAY && c->kv[i].sub != GGUF_TYPE_STRING); return c->kv[i].raw.data(); }
const char * gguf_get_arr_str(const gguf_context * c, int64_t i, size_t k) { GGML_ASSERT(c->kv.at(i).type == GGUF_TYPE_ARRAY && c->kv[i].sub == GGUF_TYPE_STRING); return c->kv[i].strs.at(k).c_str(); }
bool he_kv_str(const gguf_context * c, const char * key, std::string & out) {
    const int64_t i = gguf_find_key(c, key); if (i < 0) return false;
    if (c->kv[i].type != GGUF_TYPE_STRING) throw std::runtime_error(std::string("wrong type for ") + key);
    out = c->kv[i].strs[0]; return true;
}
bool he_kv_int(const gguf_context * c, const char * key, bool want_bool, int64_t & out) {
    const int64_t i = gguf_find_key(c, key); if (i < 0) return false;
    const kv_item & it = c->kv[i]; const void * p = it.raw.data();
    if (want_bool != (it.type == GGUF_TYPE_BOOL)) throw std::runtime_error(std::string("wrong type for ") + key);
    switch (it.type) {
        case GGUF_TYPE_BOOL: out = *(const uint8_t *) p != 0; return true;
        case GGUF_TYPE_UINT8:  { uint8_t v;  memcpy(&v, p, sizeof v); out = v; return true; }
        case GGUF_TYPE_INT8:   { int8_t v;   memcpy(&v, p, sizeof v); out = v; return true; }
        case GGUF_TYPE_UINT16: { uint16_t v; memcpy(&v, p, sizeof v); out = v; return true; }
        case GGUF_TYPE_INT16:  { int16_t v;  memcpy(&v, p, sizeof v); out = v; return true; }
        case GGUF_TYPE_UINT32: { uint32_t v; memcpy(&v, p, sizeof v); out = v; return true; }
        case GGUF_TYPE_INT32:  { int32_t v;  memcpy(&v, p, sizeof v); out = v; return true; }
        default: throw std::runtime_error(std::string("wrong type for ") + key);
    }
}

struct he_vocab { llama_vocab v; std::string tmpl; std::vector<std::pair<std::string, uint32_t>> marks; /* longest first */ };
extern "C" he_vocab * he_vocab_open(const char * path, char * err, size_t cap) {
    try {
        std::unique_ptr<he_vocab> h(new he_vocab);
        { gguf_context c; read_meta(path, c); llama_model_loader ml; ml.metadata = &c; he_kv_str(&c, "general.architecture", ml.kv.arch); h->v.load(ml, ml.kv); he_kv_str(&c, "tokenizer.chat_template", h->tmpl); }
#ifdef __GLIBC__
        malloc_trim(0); /* the copy of the file's texts, 5 MB: the C library would keep it, and the weights need the room */
#endif
        for (uint32_t i = 0; i < h->v.n_tokens(); i++) if (h->v.token_get_attr((llama_token) i) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN)) { const std::string t = h->v.token_get_text((llama_token) i); if (!t.empty()) h->marks.emplace_back(t, i); }
        std::stable_sort(h->marks.begin(), h->marks.end(), [](const auto & x, const auto & y) { return x.first.size() > y.first.size(); });
        return h.release();
    } catch (const std::exception & e) { snprintf(err, cap, "%s", e.what()); return nullptr; }
}
extern "C" void he_vocab_close(he_vocab * h) { delete h; }
extern "C" int32_t he_vocab_size(const he_vocab * h) { return (int32_t) h->v.n_tokens(); }
extern "C" int32_t he_vocab_encode(const he_vocab * h, const char * text, size_t len, int special, uint32_t * out, int32_t cap) {
    const std::vector<llama_token> t = h->v.tokenize(std::string(text, len), !(special & 2), (special & 1) != 0);
    if ((int64_t) t.size() > cap) return -(int32_t) t.size();
    for (size_t i = 0; i < t.size(); i++) out[i] = (uint32_t) t[i];
    return (int32_t) t.size();
}
extern "C" int32_t he_vocab_piece(const he_vocab * h, uint32_t id, int special, char * out, int32_t cap) { return h->v.token_to_piece((llama_token) id, out, cap, 0, special != 0); }
extern "C" int he_vocab_is_eog(const he_vocab * h, uint32_t id) { return h->v.is_eog((llama_token) id); }
extern "C" int32_t he_vocab_bos(const he_vocab * h) { return h->v.token_bos(); }
extern "C" int32_t he_vocab_eos(const he_vocab * h) { return h->v.token_eos(); }
extern "C" size_t he_vocab_marker_at(const he_vocab * h, const char * text, size_t len, uint32_t * id) {
    for (const auto & m : h->marks) if (m.first.size() <= len && !memcmp(m.first.data(), text, m.first.size())) { *id = m.second; return m.first.size(); }
    return 0;
}
extern "C" const char * he_vocab_chat_template(const he_vocab * h) { return h->tmpl.empty() ? nullptr : h->tmpl.c_str(); }
